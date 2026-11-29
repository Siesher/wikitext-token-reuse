"""Learn the conditional chance of a token returning beyond a known loader queue."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

from token_reuse.article_gate import _Trace
from token_reuse.cache import Array, Record


@dataclass
class CandidateSet:
    """Collect ordered decisions from a fixed teacher with a complete residual target."""

    depth: int
    stop: int
    horizon: int = field(default=16, kw_only=True)
    _examples: list[tuple[int, Array, Array]] = field(default_factory=list, init=False)
    _eligible_before_purge: int = field(default=0, init=False)
    _last_step: int = field(default=-1, init=False)

    def __post_init__(self) -> None:
        if self.depth < 0 or self.horizon < 1 or self.stop < 1:
            raise ValueError("Expected a nonnegative queue depth and positive horizon and stop")

    def observe(self, step: int, ids: Array, x: Array) -> None:
        """Collect boundary candidates unseen in the visible queue at the end of a batch."""
        if not self._last_step < step < self.stop:
            raise ValueError("Expected unique increasing steps within the specified period")
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or x.ndim != 2 or len(x) != len(ids):
            raise ValueError("Expected an ID vector and one feature row per token")
        self._last_step = step
        self._eligible_before_purge += len(ids)
        if step + self.depth + self.horizon < self.stop and ids.size:
            self._examples.append((step, ids.copy(), np.array(x, dtype=np.float32, order="C", copy=True)))

    def labeled_rows(self, trace: _Trace) -> tuple[Array, Array]:
        """Join decisions to the first subsequent occurrence strictly inside the period.

        Returns:
            Candidate features and binary labels in chronological decision order. Each
            positive has its first future touch in [step+depth+1, step+depth+horizon].
        """
        features, lag, _ = self.timing_rows(trace)
        return features, (lag <= self.horizon).astype(np.uint8)

    def timing_rows(self, trace: _Trace) -> tuple[Array, Array, Array]:
        """Return features, truncated residual delays and chronological decision group sizes.

        Delays start at one on the first batch after the queue. A delay of
        horizon+1 denotes no return during the fully observed target window.
        """
        if self.stop > len(trace.rows):
            raise ValueError("The requested target period extends beyond the available trace")
        if not self._examples:
            return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        following = np.full(len(trace.prior), self.stop, dtype=np.int64)
        cursor = self._examples[-1][0] + self.depth + self.horizon
        batches = []
        for step, ids, _ in reversed(self._examples):
            while cursor > step:
                following[trace.rows[cursor].ids] = cursor
                cursor -= 1
            if np.any(ids < 0) or np.any(ids >= len(following)):
                raise ValueError("Candidate ID outside the trace vocabulary")
            gap = following[ids] - step
            if np.any(gap <= self.depth):
                raise ValueError("Teacher yielded a candidate already present in the visible queue")
            batches.append(np.minimum(gap - self.depth, self.horizon + 1))
        features = np.concatenate([x for _, _, x in self._examples])
        groups = np.array([len(ids) for _, ids, _ in self._examples], dtype=np.int64)
        return features, np.concatenate(batches[::-1]), groups

    def summary(self, labels: Array) -> Record:
        """Describe the positive rate, risk set, and rows purged at the right boundary."""
        return {
            "depth": self.depth,
            "horizon_after_queue": self.horizon,
            "stop_batch_exclusive": self.stop,
            "first_labeled_decision": self._examples[0][0] if self._examples else None,
            "last_labeled_decision": self._examples[-1][0] if self._examples else None,
            "labeled_decisions": len(self._examples),
            "candidate_rows": len(labels),
            "purged_candidate_rows": self._eligible_before_purge - len(labels),
            "positive_rows": int(labels.sum()),
            "positive_fraction": float(labels.mean()) if labels.size else None,
        }


@dataclass
class QueueScorer:
    """Frozen CatBoost scorer used on causal candidate features during replay."""

    model: CatBoostClassifier

    def __call__(self, features: Array) -> Array:
        """Predict per-candidate conditional return probabilities on one CPU thread."""
        return np.asarray(self.model.predict_proba(features, thread_count=1)[:, 1])


def fit_model(samples: CandidateSet, trace: _Trace) -> tuple[QueueScorer, Record]:
    """Fit a single depth-specific model from fully labeled teacher decisions."""
    x, y = samples.labeled_rows(trace)
    if not y.size or not y.any() or y.all():
        raise ValueError("A conditional fit requires observed examples of both outcome classes")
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
    model.fit(x, y)
    return QueueScorer(model), {**samples.summary(y), "config": config, "fit_seconds": perf_counter() - then}


def diagnose_model(
    samples: CandidateSet, trace: _Trace, scorer: Callable[[Array], Array], *, strong_column: int
) -> Record:
    """Compare residual AP over the same fixed-teacher candidates and target window."""
    x, y = samples.labeled_rows(trace)
    report = samples.summary(y)
    if not y.any():
        return {**report, "model_ap": None, "control_ap": None}
    scores = np.asarray(scorer(x))
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Expected one finite probability for every evaluated candidate")
    return {
        **report,
        "model_ap": float(average_precision_score(y, scores)),
        "control_ap": float(average_precision_score(y, x[:, strong_column])),
    }
