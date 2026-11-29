"""Build compact observations for an arbitrary chronological evaluation interval."""

from __future__ import annotations

from collections import deque
from itertools import chain

import numpy as np

from token_reuse.data import FEATURES, VOCAB, Array


def evaluation_rows(
    stream: Array, start: int, stop: int, *, batch_size: int = 1024, horizon: int = 100
) -> dict[str, Array]:
    """Build the six original features and complete forward labels for batches [start, stop).

    Args:
        stream: Token IDs in original corpus order, including the prefix before evaluation.
        start: First evaluation batch, numbered from zero at the start of the corpus.
        stop: Exclusive end of the evaluation interval.
        batch_size: Number of consecutive tokens per complete batch.
        horizon: Number of future batches in the binary target. Count features always use 10 and 100.

    Returns:
        Arrays ``x``, ``y``, ``batch`` and ``token`` ordered by batch and token ID, plus the
        vocabulary mask ``known_before`` immediately before the first evaluation batch.
    """
    if stream.ndim != 1 or stream.dtype.kind not in "iu" or not stream.size:
        raise ValueError("Expected a nonempty vector of integer token IDs")
    if not 1 <= batch_size <= np.iinfo(np.uint16).max:
        raise ValueError("Per-batch counts must fit uint16")
    if not (horizon >= 1 and 0 <= start < stop and stop + horizon <= stream.size // batch_size):
        raise ValueError("Evaluation requires a nonempty batch interval and a complete future horizon")
    blocks = stream[: (stop + horizon) * batch_size].reshape(-1, batch_size)
    if blocks.min() < 0 or blocks.max() >= VOCAB:
        raise ValueError("Token ID outside the declared vocabulary")

    events = [np.unique(block, return_counts=True) for block in blocks[start:stop]]
    offsets = np.r_[0, np.cumsum([len(ids) for ids, _ in events], dtype=np.int64)]
    length = int(offsets[-1])
    x = np.empty((length, len(FEATURES)), dtype="<f4")
    y = np.empty(length, dtype="u1")
    batch = np.empty(length, dtype="<i4")
    token = np.empty(length, dtype="<i4")

    recent: deque[tuple[Array, Array]] = deque()
    total = np.zeros(VOCAB, dtype=np.int64)
    last10, last100 = np.zeros_like(total), np.zeros_like(total)
    first = np.full(VOCAB, -1, dtype=np.int32)
    last, visits = first.copy(), np.zeros(VOCAB, dtype=np.int32)
    prefix = (np.unique(block, return_counts=True) for block in blocks[:start])
    known_before = np.zeros(VOCAB, dtype=bool)
    for t, (ids, counts) in enumerate(chain(prefix, events)):
        if len(recent) >= 10:
            expired, amounts = recent[-10]
            last10[expired] -= amounts
        if len(recent) == 100:
            expired, amounts = recent.popleft()
            last100[expired] -= amounts
        recent.append((ids, counts))
        total[ids] += counts
        last10[ids] += counts
        last100[ids] += counts
        seen = visits[ids] > 0
        if t < start:
            known_before[ids] = True
        else:
            i = t - start
            span = slice(offsets[i], offsets[i + 1])
            values = x[span]
            values[:, 0], values[:, 1], values[:, 2], values[:, 3] = counts, last10[ids], last100[ids], total[ids]
            values[:, 4:] = np.nan
            previous = ids[seen]
            values[seen, 4] = t - last[previous]
            values[seen, 5] = (t - first[previous]) / visits[previous]
            batch[span] = t
            token[span] = ids
        first[ids[~seen]] = t
        last[ids] = t
        visits[ids] += 1

    following = np.full(VOCAB, stop + horizon, dtype=np.int64)
    for t in reversed(range(stop, stop + horizon)):
        following[blocks[t]] = t
    for i in reversed(range(len(events))):
        ids = events[i][0]
        t = start + i
        y[offsets[i] : offsets[i + 1]] = following[ids] - t <= horizon
        following[ids] = t
    return {"x": x, "y": y, "batch": batch, "token": token, "known_before": known_before}
