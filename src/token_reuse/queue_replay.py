"""Replay equal-depth loader queues with optional ML ranking beyond their visible horizon."""

from __future__ import annotations

from collections.abc import Callable, Generator
from time import process_time_ns

import numpy as np

from token_reuse.article_gate import ROW_BYTES, _Trace
from token_reuse.article_rerank import _blend
from token_reuse.cache import BLOCK_BATCHES, Array, Record, _metrics

FEATURES = (
    "frozen_batch_prior",
    "cumulative_batch_incidence",
    "decayed_batch_activity",
    "age_batches",
    "same_article",
    "common_in_early_documents",
    "gate_score",
)
Observer = Callable[[int, Array, Array], None]
Scorer = Callable[[Array], Array]


def retention_steps(
    trace: _Trace,
    start: int,
    stop: int,
    *,
    depth: int,
    capacity: int,
    alpha: float = 0.0,
    scorer: Scorer | None = None,
    observer: Observer | None = None,
    warmup: int = 100,
    band: int = 32,
    half_life: float = 2.0,
    prior_weight: float = 8.0,
    article_gate: bool = True,
) -> Generator[Array, None, Record]:
    """Apply the exact loader queue then rerank near-threshold candidates with no visible hit.

    Args:
        trace: Unique IDs and article positions per batch, a frozen prefix prior and start snapshots.
        start: First batch of the episode. The initial GPU cache is empty.
        stop: Exclusive end of the episode, with a full queue available through its last decision.
        depth: Number of subsequent loader batches visible at each decision.
        capacity: Maximum number of resident optimizer-state rows after each update.
        alpha: Rank weight assigned to the learned scorer within the contested band.
        scorer: One numeric score for each candidate feature row.
        observer: Receives the decision batch, candidate IDs, and current features, including during warmup.
        warmup: Initial episode batches to exclude from metrics while advancing every state.
        band: Maximum number of baseline candidates on each side of the cutoff to reconsider.
        half_life: Number of batches for the recency term to decay by half.
        prior_weight: Weight on the frozen historical per-batch incidence in the fallback.
        article_gate: Suppress the recency term across an article boundary when true.

    Yields:
        Read-only resident IDs after each batch in [start, stop), including warmup. A consumer
        may issue GPU work between calls; this time is outside the policy timer.

    Returns:
        Cache counts, payload bytes, paired block totals and mean process CPU microseconds per
        measured batch. The decision timer includes scanning the known queue of per-batch unique IDs,
        feature maintenance, inference and selection. It excludes tokenization, prefix setup and transfers.
    """
    if not (0 <= start < stop and 0 <= warmup < stop - start and depth >= 0 and stop + depth <= len(trace.rows)):
        raise ValueError("Expected an episode with a complete loader queue and nonempty measurement")
    if capacity <= 0 or band <= 0 or not 0 <= alpha <= 1 or (alpha > 0 and scorer is None):
        raise ValueError("Expected positive capacity and band, and a scorer for positive alpha")
    if not np.isfinite(half_life) or half_life <= 0 or not np.isfinite(prior_weight) or prior_weight < 0:
        raise ValueError("Expected finite positive half-life and nonnegative prior weight")
    log_decay = -1.0 / half_life
    last, recent = (arr.copy() for arr in trace.snapshots[start])
    last_document = np.full(len(last), -1, dtype=np.int32)
    active = np.zeros(len(last), dtype=np.int32)
    use_features = observer is not None or alpha > 0
    if half_life != 2.0:
        # The shared snapshot stores only the original two-batch half-life.
        last.fill(-1)
        recent.fill(0.0)
    if use_features or half_life != 2.0:
        for prefix_step, row in enumerate(trace.rows[:start]):
            if use_features:
                active[row.ids] += 1
            if half_life != 2.0:
                recent[row.ids] = 1 + recent[row.ids] * np.exp2(log_decay * (prefix_step - last[row.ids]))
                last[row.ids] = prefix_step
    next_use = np.full(len(last), -1, dtype=np.int64)
    resident = np.empty(0, dtype=np.intp)
    measured = stop - start - warmup
    counts = np.empty((measured, 4), dtype=np.int64)
    elapsed_ns = inference_ns = scored_rows = band_rows = band_decisions = 0

    for step in range(start, stop):
        before = process_time_ns()
        row = trace.rows[step]
        seen = row.ids
        cold = int(np.count_nonzero(last[seen] == -1))
        recent[seen] = 1 + recent[seen] * np.exp2(log_decay * (step - last[seen]))
        last[seen] = step
        last_document[seen] = row.last_documents
        if use_features:
            active[seen] += 1
        pool = np.union1d(resident, seen)
        misses = len(pool) - len(resident)
        measure = step >= start + warmup
        if len(pool) > capacity:
            # Walk only the observable queue, writing the nearest use last. Older entries have expired.
            for future in range(step + depth, step, -1):
                next_use[trace.rows[future].ids] = future
            nearest = np.where(next_use[pool] > step, next_use[pool], step + depth + 1)
            age = step - last[pool]
            decayed = recent[pool] * np.exp2(log_decay * age)
            same_article = last_document[pool] == row.end_document
            gate_score = prior_weight * trace.prior[pool] + (decayed * same_article if article_gate else decayed)
            order = np.lexsort((pool, -gate_score, nearest))
            resident = pool[order[:capacity]]
            n_visible = int(np.count_nonzero(nearest <= step + depth))
            if n_visible < capacity:
                left = max(n_visible, capacity - band)
                idx = order[left : capacity + band]
                if measure:
                    band_decisions += 1
                    band_rows += len(idx)
                if use_features:
                    ids = pool[idx]
                    x = np.column_stack(
                        (
                            trace.prior[ids],
                            active[ids] / (step + 1),
                            decayed[idx],
                            age[idx],
                            same_article[idx],
                            trace.common[ids],
                            gate_score[idx],
                        )
                    ).astype(np.float32)
                    if observer is not None:
                        observer(step, ids, x)
                    if scorer is not None and alpha > 0:
                        predict_start = process_time_ns()
                        learned = np.asarray(scorer(x))
                        if measure:
                            inference_ns += process_time_ns() - predict_start
                            scored_rows += len(ids)
                        if learned.shape != ids.shape or not np.isfinite(learned).all():
                            raise ValueError("Scorer must return one finite value per candidate")
                        replacement = _blend(gate_score[idx], learned, alpha)[: capacity - left]
                        resident[left:] = ids[replacement]
        else:
            resident = pool
        if measure:
            elapsed_ns += process_time_ns() - before
            counts[step - start - warmup] = len(seen), len(seen) - misses, cold, len(pool) - len(resident)

        resident.setflags(write=False)
        yield resident

    return {
        **_metrics(counts, ROW_BYTES),
        "capacity_rows": capacity,
        "row_bytes": ROW_BYTES,
        "persistent_budget_bytes": ROW_BYTES * capacity,
        "warmup_batches": warmup,
        "first_measured_batch": start + warmup,
        "stop_batch_exclusive": stop,
        "measured_batches": measured,
        "band_decisions": band_decisions,
        "band_candidate_rows": band_rows,
        "scored_candidate_rows": scored_rows,
        "decision_cpu_us_per_batch": elapsed_ns / (1000 * measured),
        "predict_us_per_batch": inference_ns / (1000 * measured),
        "block_traffic_bytes": [
            _metrics(counts[i : i + BLOCK_BATCHES], ROW_BYTES)["traffic_bytes"]
            for i in range(0, measured, BLOCK_BATCHES)
        ],
    }


def replay(
    trace: _Trace,
    start: int,
    stop: int,
    *,
    depth: int,
    capacity: int,
    alpha: float = 0.0,
    scorer: Scorer | None = None,
    observer: Observer | None = None,
    warmup: int = 100,
    band: int = 32,
    half_life: float = 2.0,
    prior_weight: float = 8.0,
    article_gate: bool = True,
) -> Record:
    """Consume one chronological retention episode and return its measured cache metrics."""
    steps = retention_steps(
        trace,
        start,
        stop,
        depth=depth,
        capacity=capacity,
        alpha=alpha,
        scorer=scorer,
        observer=observer,
        warmup=warmup,
        band=band,
        half_life=half_life,
        prior_weight=prior_weight,
        article_gate=article_gate,
    )
    while True:
        try:
            next(steps)
        except StopIteration as end:
            return end.value
