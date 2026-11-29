"""Replay the optimizer-state cache with a bounded queue of known future token IDs."""

from __future__ import annotations

from time import process_time_ns

import numpy as np
from numpy.typing import ArrayLike

from token_reuse import article_gate as gate
from token_reuse.cache import Array, Record, _metrics

DEPTHS = (0, 1, 4, 16, 100)


def _next_batches(trace: gate._Trace, start: int, stop: int, depth: int) -> list[Array]:
    """Index the first subsequent touch for each batch-ID pair, including the queue after stop."""
    end = stop + depth
    following = np.full(len(trace.prior), end, dtype=np.int64)
    result: list[Array] = []
    for step in reversed(range(start, end)):
        ids = trace.rows[step].ids
        if step < stop:
            result.append(following[ids])
        following[ids] = step
    result.reverse()
    return result


def _retain(pool: Array, priority: Array, next_batch: Array, step: int, depth: int, capacity: int) -> Array:
    """Resolve equal visible next-use times by fallback score and then by increasing token ID."""
    if depth:
        # All unobserved returns have one rank, regardless of their true order beyond the queue.
        visible = np.minimum(next_batch[pool], step + depth + 1)
        order = np.lexsort((pool, -priority, visible))
    else:
        order = np.lexsort((pool, -priority))
    return pool[order[:capacity]]


def _replay(
    trace: gate._Trace, following: list[Array], start: int, stop: int, capacity: int, depth: int, warmup: int
) -> Record:
    """Measure a single queue depth with the uniform zero-multiplier article-gate fallback."""
    last, recent = (a.copy() for a in trace.snapshots[start])
    document = np.full(len(last), -1, dtype=np.int32)
    next_batch = np.full(len(last), stop + depth, dtype=np.int64)
    resident = trace.rows[start].ids[:0]
    counts = np.empty((stop - start - warmup, 4), dtype=np.int64)
    elapsed_ns = 0
    for step in range(start, stop):
        before = process_time_ns()
        row = trace.rows[step]
        seen = row.ids
        cold = int(np.count_nonzero(last[seen] == -1))
        recent[seen] = 1.0 + recent[seen] * np.exp2(-0.5 * (step - last[seen]))
        last[seen] = step
        document[seen] = row.last_documents
        if depth:
            next_batch[seen] = following[step - start]
        pool = np.union1d(resident, seen)
        misses = len(pool) - len(resident)
        if len(pool) > capacity:
            local = recent[pool] * np.exp2(-0.5 * (step - last[pool]))
            local[document[pool] != row.end_document] = 0.0
            priority = local + 8.0 * trace.prior[pool]
            resident = _retain(pool, priority, next_batch, step, depth, capacity)
        else:
            resident = pool
        if step >= start + warmup:
            elapsed_ns += process_time_ns() - before
            counts[step - start - warmup] = len(seen), len(seen) - misses, cold, len(pool) - len(resident)
    return {
        **_metrics(counts, gate.ROW_BYTES),
        "decision_cpu_us_per_batch": elapsed_ns / (1_000 * len(counts)),
    }


def run_queue(
    stream: ArrayLike,
    boundaries: ArrayLike,
    periods: dict[str, tuple[int, int]],
    *,
    batch_size: int = 1024,
    capacity: int | None = None,
) -> Record:
    """Measure a finite ready-made loader queue alongside the same fallback with no queue.

    Args:
        stream: Nonnegative token IDs in absolute corpus order.
        boundaries: Increasing token offsets marking new articles, with zero implicit.
        periods: Half-open evaluation intervals after calibration, with a complete lookahead tail.
        batch_size: Number of consecutive token IDs per batch.
        capacity: Number of persistent rows. Defaults to the primary article-gate budget.

    Returns:
        JSON-compatible accounting by period and queue depth. The CPU decision timer consumes a
        prepared next-touch index. It excludes building that index, reading or tokenizing data,
        copying tensors, and GPU work. No absent candidate is prefetched into the cache.
    """
    ids = np.asarray(stream)
    starts = np.asarray(boundaries)
    if ids.ndim != 1 or ids.dtype.kind not in "ui" or not ids.size or ids.min() < 0:
        raise ValueError("Expected a nonempty vector of nonnegative integer token IDs")
    if starts.ndim != 1 or (starts.size and starts.dtype.kind not in "ui"):
        raise ValueError("Document starts must be an integer vector")
    if starts.size and (starts[0] < 0 or starts[-1] > len(ids) or np.any(starts[1:] <= starts[:-1])):
        raise ValueError("Expected strictly increasing document starts within the stream")
    starts = starts.astype(np.int64, copy=False)
    if not starts.size or starts[0] != 0:
        starts = np.r_[0, starts]
    if not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if capacity is None:
        capacity = gate.CAPACITIES[0]
    if not isinstance(capacity, (int, np.integer)) or isinstance(capacity, bool) or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    capacity = int(capacity)
    max_depth = max(DEPTHS)
    if not periods or any(
        start < gate.CALIBRATION_STOP or stop - start <= gate.WARMUP or stop + max_depth > len(ids) // batch_size
        for start, stop in periods.values()
    ):
        raise ValueError("Expected a full evaluation interval after calibration and a complete future queue")

    before = process_time_ns()
    trace = gate._prepare(
        ids,
        starts,
        batch_size,
        gate.FIT_STOP,
        {s for s, _ in periods.values()},
        max(e for _, e in periods.values()) + max_depth,
    )
    prepare_seconds = (process_time_ns() - before) / 1e9
    result: dict[str, Record] = {}
    for name, (start, stop) in periods.items():
        before = process_time_ns()
        following = _next_batches(trace, start, stop, max_depth)
        index_seconds = (process_time_ns() - before) / 1e9
        result[name] = {
            "first_measured_batch": start + gate.WARMUP,
            "stop_batch_exclusive": stop,
            "measured_batches": stop - start - gate.WARMUP,
            "next_index_prepare_cpu_seconds": index_seconds,
            "depths": {
                str(depth): _replay(trace, following, start, stop, capacity, depth, gate.WARMUP) for depth in DEPTHS
            },
        }
    return {
        "capacity_rows": capacity,
        "persistent_budget_bytes": capacity * gate.ROW_BYTES,
        "row_bytes": gate.ROW_BYTES,
        "fit_stop_batch": gate.FIT_STOP,
        "warmup_batches": gate.WARMUP,
        "fallback": "uniform article gate with multipliers (0, 0)",
        "queue_payload_bytes_int32": {str(depth): depth * batch_size * 4 for depth in DEPTHS},
        "timing_scope": "CPU decision on preindexed IDs; excludes index construction, loader, transfers and GPU",
        "trace_prepare_cpu_seconds": prepare_seconds,
        "periods": result,
    }
