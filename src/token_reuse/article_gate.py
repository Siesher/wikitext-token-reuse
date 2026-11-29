"""Calibrate a document-dependent cache priority on the chronological WikiText stream."""

from __future__ import annotations

from dataclasses import dataclass
from time import process_time_ns

import numpy as np
from numpy.typing import ArrayLike

from token_reuse.cache import BLOCK_BATCHES, Array, Record, _metrics

FIT_STOP = 6000
CALIBRATION_STOP = 8000
WARMUP = 100
CAPACITIES = (2048, 1984)
ROW_BYTES = 2 * 896 * 4


@dataclass
class _Batch:
    ids: Array
    last_documents: Array
    end_document: int


@dataclass
class _Trace:
    rows: list[_Batch]
    snapshots: dict[int, tuple[Array, Array]]
    prior: Array
    common: Array
    fit_documents: int


def _prepare(ids: Array, starts: Array, size: int, fit: int, snapshots: set[int], stop: int) -> _Trace:
    """Collect each ID's actual last document, frozen prior and causal episode-start states."""
    vocab = int(ids[: stop * size].max()) + 1
    active = np.zeros(vocab, dtype=np.int64)
    doc_count = np.zeros(vocab, dtype=np.int64)
    observed_starts = starts[starts < fit * size]
    completed = len(observed_starts) - 1
    for left, right in zip(observed_starts[:-1], observed_starts[1:], strict=True):
        doc_count[np.unique(ids[left:right])] += 1
    last = np.full(vocab, -1, dtype=np.int64)
    recent = np.zeros(vocab, dtype=np.float64)
    prefix = {}
    rows = []
    for step in range(stop):
        if step in snapshots:
            prefix[step] = (last.copy(), recent.copy())
        left, right = step * size, (step + 1) * size
        unique, reverse_pos = np.unique(ids[left:right][::-1], return_index=True)
        doc = int(np.searchsorted(starts, right - 1, side="right")) - 1
        if starts[doc] <= left:
            last_documents = np.full(len(unique), doc, dtype=np.int32)
        else:
            last_documents = np.searchsorted(starts, right - 1 - reverse_pos, side="right").astype(np.int32) - 1
        rows.append(_Batch(unique, last_documents, doc))
        if step < fit:
            active[unique] += 1
        recent[unique] = 1.0 + recent[unique] * np.exp2(-0.5 * (step - last[unique]))
        last[unique] = step
    prior = active / fit
    common = (100 * doc_count >= completed) if completed else np.zeros(vocab, dtype=bool)
    return _Trace(rows, prefix, prior, common, completed)


def _replay(trace: _Trace, start: int, stop: int, capacity: int, factors: tuple[float, float], warmup: int) -> Record:
    """Recompute all candidate scores after each batch with deterministic ascending-ID ties."""
    last, recent = (arr.copy() for arr in trace.snapshots[start])
    document = np.full(len(last), -1, dtype=np.int32)
    scale = np.where(trace.common, factors[1], factors[0])
    gated = factors != (1.0, 1.0)
    resident = np.empty(0, dtype=np.intp)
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
        pool = np.union1d(resident, seen)
        misses = len(pool) - len(resident)
        if len(pool) > capacity:
            local = recent[pool] * np.exp2(-0.5 * (step - last[pool]))
            if gated:
                local *= np.where(document[pool] == row.end_document, 1.0, scale[pool])
            priority = local + 8.0 * trace.prior[pool]
            order = np.lexsort((pool, -priority))
            resident = pool[order[:capacity]]
        else:
            resident = pool
        if step >= start + warmup:
            elapsed_ns += process_time_ns() - before
            counts[step - start - warmup] = len(seen), len(seen) - misses, cold, len(pool) - len(resident)

    first = start + warmup
    return {
        "capacity_rows": capacity,
        "persistent_budget_bytes": ROW_BYTES * capacity,
        "row_bytes": ROW_BYTES,
        "first_measured_batch": first,
        "stop_batch_exclusive": stop,
        "warmup_batches": warmup,
        "measured_batches": len(counts),
        "policy_us_per_batch": elapsed_ns / (1000 * len(counts)),
        **_metrics(counts, ROW_BYTES),
        "blocks": [
            {
                "first_batch": first + i,
                "stop_batch_exclusive": min(first + i + BLOCK_BATCHES, stop),
                **_metrics(counts[i : i + BLOCK_BATCHES], ROW_BYTES),
            }
            for i in range(0, len(counts), BLOCK_BATCHES)
        ],
    }


def _select(grid: dict[tuple[float, float], int], *, uniform: bool) -> tuple[float, float]:
    candidates = [pair for pair in grid if not uniform or pair[0] == pair[1]]
    # Prefer the smallest total attenuation. On a symmetric tie protect common IDs.
    return min(candidates, key=lambda pair: (grid[pair], -sum(pair), -pair[1]))


def run_gate(
    stream: ArrayLike, boundaries: ArrayLike, periods: dict[str, tuple[int, int]], *, batch_size: int = 1024
) -> Record:
    """Fit article gate multipliers on batches [6000, 8000) and replay both fixed cache sizes.

    Args:
        stream: Flat array of nonnegative vocabulary IDs in corpus order.
        boundaries: Strictly increasing token offsets where new articles start. Zero
            is implicit. A trailing stream-length offset is accepted.
        periods: Named half-open intervals of full batches after calibration, each longer than 100.
        batch_size: Number of tokens per full batch.

    Returns:
        Frozen priors and selection protocol metadata, the full byte calibration grid,
        and periods keyed by capacity and policy name. CPU times cover the measured
        update and retention decision using previously extracted batch IDs and document positions.
    """
    ids = np.asarray(stream)
    starts = np.asarray(boundaries)
    if ids.ndim != 1 or ids.dtype.kind not in "ui" or not ids.size or ids.min() < 0:
        raise ValueError("Expected a nonempty vector of nonnegative integer token IDs")
    if starts.ndim != 1 or (starts.size and starts.dtype.kind not in "ui"):
        raise ValueError("Document starts must be an integer vector")
    if starts.size and (starts[0] < 0 or starts[-1] > len(ids) or np.any(starts[1:] <= starts[:-1])):
        raise ValueError("Expected strictly increasing document starts within the stream")
    starts = np.asarray(starts, dtype=np.int64)
    if not starts.size or starts[0] != 0:
        starts = np.r_[0, starts]
    if not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not periods or any(
        start < CALIBRATION_STOP or stop - start <= WARMUP or stop > len(ids) // batch_size
        for start, stop in periods.values()
    ):
        raise ValueError("Expected complete post-calibration periods with at least one measured batch")
    last = max(stop for _, stop in periods.values())
    before = process_time_ns()
    trace = _prepare(ids, starts, batch_size, FIT_STOP, {FIT_STOP, *(start for start, _ in periods.values())}, last)
    prepare_seconds = (process_time_ns() - before) / 1e9
    grid = {
        (rare, common): _replay(trace, FIT_STOP, CALIBRATION_STOP, CAPACITIES[0], (rare, common), WARMUP)[
            "traffic_bytes"
        ]
        for rare in (0.0, 0.5, 1.0)
        for common in (0.0, 0.5, 1.0)
    }
    selected = {"strong": (1.0, 1.0), "uniform": _select(grid, uniform=True), "grouped": _select(grid, uniform=False)}
    results: dict[str, dict[str, Record]] = {}
    for name, (start, stop) in periods.items():
        results[name] = {}
        for capacity in CAPACITIES:
            per_pair = {
                pair: _replay(trace, start, stop, capacity, pair, WARMUP) for pair in dict.fromkeys(selected.values())
            }
            results[name][str(capacity)] = {key: per_pair[pair] for key, pair in selected.items()}
    return {
        "fit_stop_batch": FIT_STOP,
        "completed_fit_documents": trace.fit_documents,
        "common_token_ids": int(trace.common.sum()),
        "trace_prepare_cpu_seconds": prepare_seconds,
        "calibration": {
            "first_batch": FIT_STOP,
            "stop_batch_exclusive": CALIBRATION_STOP,
            "capacity_rows": CAPACITIES[0],
            "warmup_batches": WARMUP,
            "grid": [
                {"rare_multiplier": rare, "common_multiplier": common, "traffic_bytes": byte_count}
                for (rare, common), byte_count in grid.items()
            ],
            "selected": {
                key: {"rare_multiplier": rare, "common_multiplier": common} for key, (rare, common) in selected.items()
            },
        },
        "periods": results,
    }
