"""Fit token-specific context contrasts from completed training-prefix return labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

Array = NDArray[Any]
CONDITIONAL_NAMES = ("conditional_return", "log_return_support")
TOPIC_NAMES = ("topic_match_current", "topic_match_previous")
RANK = 24
PRIOR_WEIGHT = 32
CONTEXT_SHRINKAGE = 8
PREVIOUS_BATCHES = 4


@dataclass(frozen=True)
class ContextReference:
    """Frozen reference-prefix statistics indexed by integer token ID."""

    conditional: Array
    embedding: Array
    direction: Array


def _batches_ok(batches: Array) -> None:
    if batches.ndim != 2 or batches.dtype.kind not in "iu" or not batches.shape[1]:
        raise ValueError("Expected complete rows of integer token IDs")


def _documents(batches: Array, vocab_size: int) -> csr_matrix:
    """Build binary batch-by-token presence in temporal order."""
    rows = [np.unique(batch).astype(np.int32) for batch in batches]
    offsets = np.r_[0, np.cumsum([len(ids) for ids in rows])]
    ids = np.concatenate(rows)
    if np.min(ids) < 0 or np.max(ids) >= vocab_size:
        raise ValueError("Token outside the reference vocabulary")
    return csr_matrix((np.ones(len(ids), dtype=np.float32), ids, offsets), shape=(len(rows), vocab_size))


def _projection(binary: csr_matrix, presence: Array) -> Array:
    n, vocab = binary.shape
    selected = (presence >= 2) & (presence <= 0.75 * n)
    rank = min(RANK, int(selected.sum()), n - 1)
    if rank < 2:
        return np.zeros((vocab, 1), dtype=np.float32)
    idf = (np.log((1 + n) / (1 + presence[selected])) + 1).astype(np.float32)
    matrix = normalize(binary[:, selected].multiply(idf).tocsr(), copy=False)
    svd = TruncatedSVD(n_components=rank, n_iter=4, random_state=42)
    with threadpool_limits(limits=1):
        svd.fit(matrix)
    embedding = np.zeros((vocab, rank), dtype=np.float32)
    embedding[selected] = svd.components_.T * idf[:, None]
    return embedding


def _unit(values: Array) -> Array:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(norms, np.finfo(np.float32).eps)


def fit_reference(batches: Array, vocab_size: int, horizon: int = 100) -> ContextReference:
    """Fit on a disjoint reference prefix with complete labels for batches t < n - horizon.

    The binary TF-IDF projection and its vocabulary use only the supplied reference.
    For each token, the supervised direction contrasts the mean unit context at
    positive vs. negative occurrences. Both class means borrow eight contexts
    from tokens of similar batch frequency. This supplies a fallback for unseen IDs.
    """
    _batches_ok(batches)
    n = len(batches)
    if vocab_size < 1 or not 1 <= horizon < n:
        raise ValueError("Need a reference vocabulary and at least one fully observed outcome")
    binary = _documents(batches, vocab_size)
    presence = np.bincount(binary.indices, minlength=vocab_size)
    embedding = _projection(binary, presence)
    projected = binary @ embedding
    sums = np.zeros((2, *embedding.shape), dtype=np.float32)
    counts = np.zeros((2, vocab_size), dtype=np.int32)
    next_time = np.full(vocab_size, n + horizon, dtype=np.int32)
    for t in range(n - 1, -1, -1):
        ids = binary.indices[binary.indptr[t] : binary.indptr[t + 1]]
        if t < n - horizon:
            labels = (next_time[ids] - t <= horizon).astype(np.intp)
            # Each token appears exactly once in ids. Subtract its own TF-IDF/SVD row.
            loo = _unit(projected[t] - embedding[ids])
            sums[labels, ids] += loo
            counts[labels, ids] += 1
        next_time[ids] = t

    groups = np.floor(np.log2(np.maximum(1, presence))).astype(np.int32)
    n_groups = int(np.max(groups)) + 1
    pool_counts = np.stack([np.bincount(groups, x, minlength=n_groups) for x in counts])
    pool_sums = np.zeros((2, n_groups, embedding.shape[1]), dtype=np.float64)
    for label in (0, 1):
        np.add.at(pool_sums[label], groups, sums[label])
    # Empty frequency bins or a class missing from a bin borrow the global class mean.
    global_means = sums.sum(axis=1, dtype=np.float64) / np.maximum(1, counts.sum(axis=1)[:, None])
    pool_means = (pool_sums + global_means[:, None, :]) / (pool_counts[:, :, None] + 1)
    means = (sums + CONTEXT_SHRINKAGE * pool_means[:, groups, :].astype(np.float32)) / (
        counts[:, :, None].astype(np.float32) + CONTEXT_SHRINKAGE
    )
    group_total = pool_counts.sum(axis=0)
    global_rate = (counts[1].sum() + 0.5) / (counts.sum() + 1)
    group_rate = (pool_counts[1] + global_rate) / (group_total + 1)
    total = counts.sum(axis=0)
    posterior = (counts[1] + PRIOR_WEIGHT * group_rate[groups]) / (total + PRIOR_WEIGHT)
    conditional = np.column_stack((posterior, np.log1p(total))).astype(np.float32)
    return ContextReference(conditional, embedding, (means[1] - means[0]).astype(np.float32))


def transform_context(ref: ContextReference, batches: Array, batch_ids: Array, token_ids: Array) -> Array:
    """Look up static priors and score current and four previous batches, excluding the token.

    Rows may be a subset in any order. The current text is available immediately
    after the observed batch. At t=0 the previous-text score is zero. No later
    batches are read. Start a new independent episode by passing its own batches.
    """
    _batches_ok(batches)
    if batch_ids.ndim != 1 or batch_ids.dtype.kind not in "iu" or token_ids.dtype.kind not in "iu":
        raise ValueError("Expected vectors of integer row keys")
    if token_ids.shape != batch_ids.shape:
        raise ValueError("Row key lengths differ")
    if not len(batch_ids):
        return np.empty((0, len(CONDITIONAL_NAMES) + len(TOPIC_NAMES)), dtype=np.float32)
    if batch_ids.min() < 0 or batch_ids.max() >= len(batches):
        raise ValueError("Batch index outside episode")
    if token_ids.min() < 0 or token_ids.max() >= len(ref.embedding):
        raise ValueError("Token outside reference vocabulary")
    binary = _documents(batches[: int(batch_ids.max()) + 1], len(ref.embedding))
    projected = binary @ ref.embedding
    output = np.empty((len(token_ids), 4), dtype=np.float32)
    output[:, :2] = ref.conditional[token_ids]
    order = np.argsort(batch_ids, kind="stable")
    ordered = batch_ids[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1, len(order)]
    for left, right in zip(starts[:-1], starts[1:], strict=True):
        positions = order[left:right]
        t = int(ordered[left])
        ids = token_ids[positions]
        current = binary.indices[binary.indptr[t] : binary.indptr[t + 1]]
        idx = np.searchsorted(current, ids)
        if (idx == len(current)).any() or (current[idx] != ids).any():
            raise ValueError("The target token must occur in the decision batch")
        previous = range(max(0, t - PREVIOUS_BATCHES), t)
        prior_mentions = np.zeros(len(ids), dtype=np.int32)
        for earlier in previous:
            prev = binary.indices[binary.indptr[earlier] : binary.indptr[earlier + 1]]
            index = np.searchsorted(prev, ids).clip(max=len(prev) - 1)
            prior_mentions += prev[index] == ids
        current_loo = _unit(projected[t] - ref.embedding[ids])
        previous_loo = _unit(
            projected[previous.start : t].sum(axis=0) - prior_mentions[:, None].astype(np.float32) * ref.embedding[ids]
        )
        output[positions, 2] = np.einsum("ij,ij->i", current_loo, ref.direction[ids])
        output[positions, 3] = np.einsum("ij,ij->i", previous_loo, ref.direction[ids])
    return output
