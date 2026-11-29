"""Learn token retention only among near-threshold candidates of the article-aware cache."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from time import perf_counter, process_time_ns

import numpy as np
from catboost import CatBoostClassifier
from numpy.typing import ArrayLike

from token_reuse.article_gate import ROW_BYTES, _prepare, _Trace
from token_reuse.cache import BLOCK_BATCHES, Array, Record, _metrics
from token_reuse.data import file_sha

TRAIN_START = 2000
TRAIN_STOP = 5500
TUNE_START = 6000
TUNE_STOP = 8000
HORIZON = 4
WARMUP = 100
CAPACITY = 2048
BAND = 32
FEATURES = (
    "frozen_batch_incidence",
    "frozen_document_incidence",
    "active_batches_total",
    "decayed_batch_incidence",
    "batches_since_last_touch",
    "last_touch_in_current_article",
    "seen_in_current_batch",
    "strong_retention_score",
)
Scorer = Callable[[Array], Array]
Example = tuple[int, Array, Array]


def _percentiles(scores: Array) -> Array:
    """Average equal ranks, with larger scores receiving larger percentiles."""
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse] / len(scores)


def _blend(strong: Array, learned: Array, alpha: float) -> Array:
    """Rank an already strong-sorted band, preserving its order on ties."""
    blended = (1 - alpha) * _percentiles(strong) + alpha * _percentiles(learned)
    return np.argsort(-blended, kind="stable")


def _run_period(
    trace: _Trace,
    documents: Array,
    start: int,
    stop: int,
    warmup: int,
    *,
    scorer: Scorer | None = None,
    alpha: float = 0.0,
    examples: list[Example] | None = None,
) -> Record:
    last, recent = (x.copy() for x in trace.snapshots[start])
    doc = np.full(len(last), -1, dtype=np.int32)
    active = np.zeros(len(last), dtype=np.int32)
    # The prefix supplies history for current and newly admitted IDs. Residency starts empty.
    for row in trace.rows[:start]:
        active[row.ids] += 1
    resident = np.empty(0, dtype=np.intp)
    counts = np.empty((stop - start - warmup, 4), dtype=np.int64)
    elapsed = inference = scored_rows = 0
    for step in range(start, stop):
        then = process_time_ns()
        row = trace.rows[step]
        ids = row.ids
        cold = int(np.count_nonzero(last[ids] == -1))
        recent[ids] = 1 + recent[ids] * np.exp2(-0.5 * (step - last[ids]))
        last[ids] = step
        doc[ids] = row.last_documents
        active[ids] += 1
        pool = np.union1d(resident, ids)
        misses = len(pool) - len(resident)
        if len(pool) > CAPACITY:
            age = step - last[pool]
            local = recent[pool] * np.exp2(-0.5 * age)
            same_article = doc[pool] == row.end_document
            score = 8.0 * trace.prior[pool] + local * same_article
            order = np.lexsort((pool, -score))
            resident = pool[order[:CAPACITY]]
            collect = examples is not None and step + HORIZON < stop
            if collect or (scorer is not None and alpha > 0):
                left = max(0, CAPACITY - BAND)
                idx = order[left : CAPACITY + BAND]
                band_ids = pool[idx]
                x = np.column_stack(
                    (
                        trace.prior[band_ids],
                        documents[band_ids],
                        active[band_ids],
                        local[idx],
                        age[idx],
                        same_article[idx],
                        age[idx] == 0,
                        score[idx],
                    )
                ).astype(np.float32)
                if collect and examples is not None:
                    examples.append((step, band_ids, x))
                if scorer is not None and alpha > 0:
                    predict_start = process_time_ns()
                    learned = scorer(x)
                    if step >= start + warmup:
                        inference += process_time_ns() - predict_start
                        scored_rows += len(band_ids)
                    replacement = _blend(score[idx], learned, alpha)[: CAPACITY - left]
                    resident[left:] = band_ids[replacement]
        else:
            resident = pool
        if step >= start + warmup:
            elapsed += process_time_ns() - then
            counts[step - start - warmup] = len(ids), len(ids) - misses, cold, len(pool) - len(resident)

    first = start + warmup
    return {
        **_metrics(counts, ROW_BYTES),
        "row_bytes": ROW_BYTES,
        "capacity_rows": CAPACITY,
        "persistent_budget_bytes": ROW_BYTES * CAPACITY,
        "warmup_batches": warmup,
        "measured_batches": len(counts),
        "first_measured_batch": first,
        "stop_batch_exclusive": stop,
        "policy_us_per_batch": elapsed / (1000 * len(counts)),
        "predict_us_per_batch": inference / (1000 * len(counts)),
        "scored_candidate_rows": scored_rows,
        "blocks": [
            {
                "first_batch": first + i,
                "stop_batch_exclusive": min(first + i + BLOCK_BATCHES, stop),
                **_metrics(counts[i : i + BLOCK_BATCHES], ROW_BYTES),
            }
            for i in range(0, len(counts), BLOCK_BATCHES)
        ],
    }


def _labels(examples: list[Example], trace: _Trace, stop: int) -> Array:
    """Label training candidates exclusively from the four subsequent training batches."""
    labels = []
    for step, ids, _ in examples:
        if step + HORIZON >= stop:
            raise ValueError("Incomplete training horizon")
        future = np.concatenate([row.ids for row in trace.rows[step + 1 : step + HORIZON + 1]])
        labels.append(np.isin(ids, future))
    return np.concatenate(labels)


def run_rerank(
    stream: ArrayLike,
    boundaries: ArrayLike,
    periods: dict[str, tuple[int, int]],
    *,
    batch_size: int = 1024,
    checkpoint_path: Path | None = None,
) -> Record:
    """Fit one near-boundary classifier, calibrate the rank mixture, and replay frozen policies.

    Args:
        stream: Ordered nonnegative integer token IDs.
        boundaries: Increasing offsets of first tokens of articles. Zero is implicit.
        periods: Named half-open batch intervals after calibration, each longer than warmup.
        batch_size: Number of tokens per full batch.
        checkpoint_path: Optional output for the single fitted CatBoost model.

    Returns:
        Selection, training statistics and per-period traffic for the control and hybrid.
    """
    ids = np.asarray(stream)
    starts = np.asarray(boundaries)
    if ids.ndim != 1 or ids.dtype.kind not in "ui" or not ids.size or ids.min() < 0:
        raise ValueError("Expected a nonempty vector of nonnegative integer token IDs")
    if starts.ndim != 1 or (starts.size and starts.dtype.kind not in "ui"):
        raise ValueError("Document starts must be an integer vector")
    if starts.size and (starts[0] < 0 or starts[-1] > len(ids) or np.any(starts[1:] <= starts[:-1])):
        raise ValueError("Expected strictly increasing starts within stream")
    starts = np.asarray(starts, dtype=np.int64)
    if not starts.size or starts[0] != 0:
        starts = np.r_[0, starts]
    if not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("Expected a positive integer batch size")
    if not periods or any(a < TUNE_STOP or b - a <= WARMUP or b * batch_size > len(ids) for a, b in periods.values()):
        raise ValueError("Expected complete post-calibration periods with at least one measured batch")
    snapshots = {TRAIN_START, TUNE_START, *(a for a, _ in periods.values())}
    trace = _prepare(ids, starts, batch_size, TRAIN_START, snapshots, max(b for _, b in periods.values()))
    train_starts = starts[starts < TRAIN_START * batch_size]
    documents = np.zeros(len(trace.prior))
    for left, right in zip(train_starts[:-1], train_starts[1:], strict=True):
        documents[np.unique(ids[left:right])] += 1
    documents /= max(1, len(train_starts) - 1)
    examples: list[Example] = []
    _run_period(trace, documents, TRAIN_START, TRAIN_STOP, 0, examples=examples)
    if not examples:
        raise ValueError("No contested cache decisions available for training")
    y = _labels(examples, trace, TRAIN_STOP)
    if y.all() or not y.any():
        raise ValueError("Contested training examples must contain both target classes")
    x_train = np.concatenate([x for _, _, x in examples])
    config = {
        "iterations": 128,
        "depth": 6,
        "learning_rate": 0.12,
        "random_seed": 42,
        "thread_count": 8,
        "verbose": False,
        "allow_writing_files": False,
    }
    model = CatBoostClassifier(**config)
    then = perf_counter()
    model.fit(x_train, y)
    fit_seconds = perf_counter() - then
    model_sha = None
    if checkpoint_path is not None:
        model.save_model(str(checkpoint_path))
        model_sha = file_sha(checkpoint_path)

    def score(x: Array) -> Array:
        return np.asarray(model.predict_proba(x, thread_count=1)[:, 1])

    grid = {
        weight: _run_period(trace, documents, TUNE_START, TUNE_STOP, WARMUP, scorer=score, alpha=weight)[
            "traffic_bytes"
        ]
        for weight in (0.0, 0.25, 0.5, 1.0)
    }
    alpha = min(grid, key=lambda a: (grid[a], a))
    results = {}
    for name, (a, b) in periods.items():
        control = _run_period(trace, documents, a, b, WARMUP)
        hybrid = _run_period(trace, documents, a, b, WARMUP, scorer=score, alpha=alpha) if alpha else control
        results[name] = {"control": control, "hybrid": hybrid}
    return {
        "selected_alpha": alpha,
        "training": {
            "first_batch": TRAIN_START,
            "stop_batch_exclusive": TRAIN_STOP,
            "prior_stop_batch_exclusive": TRAIN_START,
            "horizon_batches": HORIZON,
            "band_half_width": BAND,
            "features": FEATURES,
            "candidate_rows": int(y.size),
            "positive_rows": int(y.sum()),
            "fit_seconds": fit_seconds,
            "checkpoint_sha256": model_sha,
            "config": config,
        },
        "calibration": {
            "first_batch": TUNE_START,
            "stop_batch_exclusive": TUNE_STOP,
            "grid": [{"alpha": a, "traffic_bytes": n} for a, n in grid.items()],
        },
        "periods": results,
    }
