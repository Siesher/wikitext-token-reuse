"""Offline reference for next-use ranking in the queue policy's contested eviction band."""

from __future__ import annotations

import numpy as np

from token_reuse.article_gate import _Trace
from token_reuse.cache import Array, Record
from token_reuse.queue_replay import replay

TAIL_BATCHES = 16


def _tail_scores(
    trace: _Trace, step: int, depth: int, ids: Array, scratch: Array, *, return_flag_only: bool = False
) -> Array:
    """Rank residual returns by their observed timing or by their binary presence."""
    scratch[ids] = 0
    for offset in range(TAIL_BATCHES, 0, -1):
        scratch[trace.rows[step + depth + offset].ids] = TAIL_BATCHES - offset + 1
    scores = scratch[ids]
    return (scores > 0).astype(np.uint8) if return_flag_only else scores


def band_oracle(
    trace: _Trace,
    start: int,
    stop: int,
    *,
    depth: int,
    capacity: int,
    rule: Record,
    warmup: int = 100,
    return_flag_only: bool = False,
) -> Record:
    """Replay a diagnostic policy with extra next-use information only inside the original band.

    Args:
        trace: Prepared historical trace, including a complete tail of further observations.
        start: First episode batch.
        stop: Exclusive end of the episode.
        depth: Number of directly visible batches used by the baseline policy.
        capacity: Maximum retained rows.
        rule: Frozen matched control parameters (half-life, prior weight and article gate).
        warmup: Number of episode batches excluded from transfer metrics.
        return_flag_only: Rank all candidates that return within the residual window equally.

    Returns:
        Simulated hits and traffic counts. Equal next-use scores retain the control order.
        The reference ranks up to 32 unknown candidates on either side of the control
        cutoff. Other rank bands and retention policies can make different choices.
    """
    if stop + depth + TAIL_BATCHES > len(trace.rows):
        raise ValueError("The offline reference requires a complete 16-batch tail beyond the visible queue")
    scratch = np.empty(len(trace.prior), dtype=np.uint8)
    scores = np.empty(0, dtype=np.uint8)

    def observe(step: int, ids: Array, _: Array) -> None:
        nonlocal scores
        scores = _tail_scores(trace, step, depth, ids, scratch, return_flag_only=return_flag_only)

    measured = replay(
        trace,
        start,
        stop,
        depth=depth,
        capacity=capacity,
        alpha=1.0,
        observer=observe,
        scorer=lambda _: scores,
        warmup=warmup,
        **rule,
    )
    return {k: value for k, value in measured.items() if k not in {"decision_cpu_us_per_batch", "predict_us_per_batch"}}
