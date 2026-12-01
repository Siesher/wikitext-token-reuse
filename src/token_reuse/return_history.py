"""Causal summaries of a token's recurrence after fully observed earlier visits."""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike, NDArray

from token_reuse.data import VOCAB, Array

RETURN_HISTORY_FEATURES = ("mature_visits", "mature_return_rate", "last16_mature_return_rate")
_RECENT_VISITS = 16


class ReturnHistoryState:
    """Track fully resolved outcomes for each token, one chronological batch at a time."""

    def __init__(self, horizon: int = 100) -> None:
        if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        self._horizon = horizon
        self._batch = 0
        self._last_seen = np.full(VOCAB, -1, dtype=np.int64)
        self._visits = np.zeros(VOCAB, dtype=np.int64)
        self._successes = np.zeros_like(self._visits)
        self._last16 = np.zeros(VOCAB, dtype=np.uint16)
        self._recent_successes = np.zeros(VOCAB, dtype=np.int8)
        self._pending: deque[Array] = deque()

    @property
    def payload_bytes(self) -> int:
        """Return bytes of persistent NumPy payloads, including retained input IDs."""
        state = (self._last_seen, self._visits, self._successes, self._last16, self._recent_successes)
        return sum(a.nbytes for a in state) + sum(ids.nbytes for ids in self._pending)

    def update(self, unique_ids: ArrayLike) -> NDArray[np.float32]:
        """Consume the next batch's sorted distinct IDs and score them in the supplied order.

        Copies the int32 IDs needed for delayed updates. Call once per batch in sequence,
        including during warm-up before the first requested prediction.
        """
        ids = np.asarray(unique_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
            raise ValueError("Expected a one-dimensional array of integer token IDs")
        if ids.size and (ids[0] < 0 or ids[-1] >= VOCAB or np.any(ids[1:] <= ids[:-1])):
            raise ValueError("Expected strictly increasing token IDs within the declared vocabulary")
        ids = ids.astype(np.int32, copy=True)
        # A visit in this batch can resolve an earlier label exactly on its right boundary.
        self._last_seen[ids] = self._batch
        if self._batch >= self._horizon:
            due = self._pending.popleft()
            returned = (self._last_seen[due] > self._batch - self._horizon).astype(np.int8)
            bits = self._last16[due]
            oldest = (bits >> (_RECENT_VISITS - 1)).astype(np.int8)
            self._recent_successes[due] += returned - oldest
            self._last16[due] = (bits << 1) | returned.astype(np.uint16)
            self._successes[due] += returned
            self._visits[due] += 1
        self._pending.append(ids)
        self._batch += 1

        count = self._visits[ids]
        result = np.empty((len(ids), len(RETURN_HISTORY_FEATURES)), dtype=np.float32)
        result[:, 0] = count
        result[:, 1] = (1 + self._successes[ids]) / (2 + count)
        result[:, 2] = (1 + self._recent_successes[ids]) / (2 + np.minimum(_RECENT_VISITS, count))
        return result


def return_history_features(
    tokens: ArrayLike, batches: ArrayLike, token_ids: ArrayLike, *, batch_size: int = 1024, horizon: int = 100
) -> NDArray[np.float32]:
    """Compute historical return rates after seeing all tokens in each queried batch.

    Args:
        tokens: Chronological Qwen2 IDs, flat or arranged in full batches. A partial flat tail is ignored.
        batches: Zero-based batch numbers for the requested observations, in any order.
        token_ids: Token present in the corresponding batch for each observation.
        batch_size: Width of each complete batch.
        horizon: Number of future batches in a return label, also its delay before inclusion here.

    Returns:
        One float32 row per supplied pair, in input order. For a query at t, a previous
        token visit at s qualifies if s + horizon <= t. Its label records a subsequent visit in
        (s, s + horizon]. The three columns contain the number of qualified visits, the
        Beta(1,1)-smoothed fraction of returns, and the same fraction over the last 16 qualified
        visits. Repeated positions of a token in one batch count as a single visit.
    """
    if not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    state = ReturnHistoryState(horizon)
    stream, query_batch, query_token = np.asarray(tokens), np.asarray(batches), np.asarray(token_ids)
    if stream.ndim not in (1, 2) or (stream.size and stream.dtype.kind not in "iu"):
        raise ValueError("Expected a flat or batched integer token stream")
    if stream.ndim == 2 and stream.shape[1] != batch_size:
        raise ValueError("Token matrix width must equal batch_size")
    if query_batch.ndim != 1 or query_token.shape != query_batch.shape:
        raise ValueError("Expected aligned one-dimensional query batches and token IDs")
    if query_batch.size and (query_batch.dtype.kind not in "iu" or query_token.dtype.kind not in "iu"):
        raise ValueError("Query batches and token IDs must be integers")

    result = np.empty((len(query_batch), len(RETURN_HISTORY_FEATURES)), dtype=np.float32)
    if not len(query_batch):
        return result
    if query_batch.min() < 0 or query_batch.max() >= stream.size // batch_size:
        raise ValueError("Query batch outside the complete token stream")
    if query_token.min() < 0 or query_token.max() >= VOCAB:
        raise ValueError("Query token ID outside the declared vocabulary")

    stop = int(query_batch.max()) + 1
    blocks = stream.reshape(-1)[: stop * batch_size].reshape(stop, batch_size)
    order = np.argsort(query_batch, kind="stable")
    offsets = np.searchsorted(query_batch[order], np.arange(stop + 1))

    for t, block in enumerate(blocks):
        ids = np.unique(block)
        features = state.update(ids)
        rows = order[offsets[t] : offsets[t + 1]]
        if rows.size:
            wanted = query_token[rows]
            positions = np.searchsorted(ids, wanted)
            if np.any(positions == len(ids)) or np.any(ids[positions] != wanted):
                raise ValueError("Query token must occur in the corresponding batch")
            result[rows] = features[positions]
    return result
