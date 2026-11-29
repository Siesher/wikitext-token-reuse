"""Causal token dispersion across batches and article boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

COLUMN_NAMES = (
    "active_batches_total",
    "batches_since_first_inclusive",
    "completed_docs_with_token",
    "completed_doc_fraction_smoothed",
    "count_in_current_doc",
    "tokens_seen_in_current_doc",
    "completed_docs_since_last_seen",
    "max_count_in_completed_doc",
)


@dataclass(slots=True)
class _Token:
    first_batch: int
    active_batches: int = 0
    completed_docs: int = 0
    last_completed_doc: int = -1
    peak_completed_count: int = 0


def build_dispersion(
    stream: ArrayLike, boundaries: ArrayLike, *, batch_size: int = 1024
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """Compute features after each full batch, aligned to its sorted distinct IDs.

    Args:
        stream: Flat array of nonnegative integer token IDs in arrival order.
        boundaries: Strictly increasing indices of first tokens of documents. The
            first document starts at zero implicitly. An optional end offset is ignored.
        batch_size: Positive number of tokens in a batch. A partial tail emits no rows.

    Returns:
        Offsets into the float32 feature matrix, and the matrix in COLUMN_NAMES order.
        Document frequency uses (documents containing the token + 0.5) / (completed
        documents + 1). The current document includes tokens through the end of the
        batch. A document closes only when its successor's first token arrives.
        The last-seen gap counts intervening completed documents; -1 means unseen in
        completed documents. The peak counts occurrences in a single completed document.
    """
    ids = np.asarray(stream)
    starts = np.asarray(boundaries)
    for name, values in (("stream", ids), ("boundaries", starts)):
        if values.ndim != 1 or (values.size and values.dtype.kind not in "ui"):
            raise ValueError(f"{name} must be a one-dimensional integer array")
    if starts.size and (starts[0] < 0 or starts[-1] > ids.size or np.any(starts[1:] <= starts[:-1])):
        raise ValueError("Document boundaries must be strictly increasing offsets within the stream")
    if not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    offsets = np.zeros(len(ids) // batch_size + 1, dtype=np.int64)
    output = []
    history: dict[int, _Token] = {}
    current_counts: dict[int, int] = {}
    doc_number = doc_start = 0
    boundary_index = int(starts.size > 0 and starts[0] == 0)

    def add_counts(token_ids: list[int], counts: list[int]) -> None:
        for token, count in zip(token_ids, counts, strict=True):
            current_counts[token] = current_counts.get(token, 0) + count

    for batch in range(len(offsets) - 1):
        left, right = batch * batch_size, (batch + 1) * batch_size
        unique_ids, counts = np.unique(ids[left:right], return_counts=True)
        if unique_ids[0] < 0:
            raise ValueError("Token IDs must be nonnegative")
        tokens = unique_ids.tolist()
        for token in tokens:
            if token not in history:
                history[token] = _Token(first_batch=batch)
            history[token].active_batches += 1

        cursor = left
        while boundary_index < len(starts) and starts[boundary_index] < right:
            boundary = int(starts[boundary_index])
            if cursor < boundary:
                segment, occurrences = np.unique(ids[cursor:boundary], return_counts=True)
                add_counts(segment.tolist(), occurrences.tolist())
            for token, count in current_counts.items():
                state = history[token]
                state.completed_docs += 1
                state.last_completed_doc = doc_number
                state.peak_completed_count = max(state.peak_completed_count, count)
            current_counts.clear()
            doc_number += 1
            doc_start = cursor = boundary
            boundary_index += 1
        if cursor == left:
            add_counts(tokens, counts.tolist())
        else:
            segment, occurrences = np.unique(ids[cursor:right], return_counts=True)
            add_counts(segment.tolist(), occurrences.tolist())

        rows = []
        for token in tokens:
            state = history[token]
            rows.append(
                (
                    state.active_batches,
                    batch - state.first_batch + 1,
                    state.completed_docs,
                    (state.completed_docs + 0.5) / (doc_number + 1),
                    current_counts.get(token, 0),
                    right - doc_start,
                    doc_number - 1 - state.last_completed_doc if state.last_completed_doc >= 0 else -1,
                    state.peak_completed_count,
                )
            )
        output.append(np.asarray(rows, dtype=np.float32))
        offsets[batch + 1] = offsets[batch] + len(tokens)
    if np.any(ids[(len(offsets) - 1) * batch_size :] < 0):
        raise ValueError("Token IDs must be nonnegative")
    features = np.concatenate(output) if output else np.empty((0, len(COLUMN_NAMES)), dtype=np.float32)
    return offsets, features
