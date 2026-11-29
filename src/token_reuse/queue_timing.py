"""Learn time-based retention scores on the same fixed-teacher candidates as the binary model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostRanker, CatBoostRegressor, Pool

from .article_gate import _Trace
from .cache import Array, Record
from .queue_model import CandidateSet

FAMILIES = ("rmse", "pairlogit")
MAX_PAIRS = 64
SEED = 42


def _sample_pairs(lag: Array, sizes: Array) -> tuple[Array, int, int]:
    """Draw up to 64 uniformly sampled distinct comparable pairs within each decision.

    The first column of each pair is the earlier token. Equal delays, including
    two censored returns, never determine a preference.
    """
    rng = np.random.default_rng(SEED)
    pairs = []
    tied = comparable = offset = 0
    for size in sizes:
        size = int(size)
        if size < 1 or offset + size > len(lag):
            raise ValueError("Invalid decision group size")
        local = lag[offset : offset + size]
        i, j = np.triu_indices(size, k=1)
        ordered = np.flatnonzero(local[i] != local[j])
        comparable += len(ordered)
        tied += len(i) - len(ordered)
        if len(ordered) > MAX_PAIRS:
            ordered = rng.choice(ordered, size=MAX_PAIRS, replace=False)
        if len(ordered):
            a, b = i[ordered], j[ordered]
            earlier = local[a] < local[b]
            pairs.append(offset + np.column_stack((np.where(earlier, a, b), np.where(earlier, b, a))))
        offset += size
    if offset != len(lag):
        raise ValueError("Decision group sizes must cover the entire delay vector")
    return np.concatenate(pairs) if pairs else np.empty((0, 2), dtype=np.int64), comparable, tied


@dataclass
class TimingScorer:
    """Score cache candidates by predicted urgency on one CPU thread."""

    family: str
    model: CatBoostRegressor | CatBoostRanker

    def __call__(self, features: Array) -> Array:
        output = np.asarray(self.model.predict(features, thread_count=1), dtype=np.float64)
        return -output if self.family == "rmse" else output

    @classmethod
    def load(cls, family: str, checkpoint: Path) -> TimingScorer:
        """Restore the fitted model and its mapping from predictions to retention scores."""
        if family not in FAMILIES:
            raise ValueError(f"Unknown timing model family: {family}")
        model = CatBoostRegressor() if family == "rmse" else CatBoostRanker()
        model.load_model(str(checkpoint))
        objective = "RMSE" if family == "rmse" else "PairLogit"
        if model.get_all_params()["loss_function"] != objective:
            raise ValueError("Checkpoint objective does not match the selected timing family")
        return cls(family, model)


def fit_timing(samples: CandidateSet, trace: _Trace, family: str, checkpoint: Path) -> tuple[TimingScorer, Record]:
    """Fit and save a conditional timing model from the strictly observed training windows."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown timing model family: {family}")
    x, lag, sizes = samples.timing_rows(trace)
    if len(lag) < 2 or np.min(lag) == np.max(lag):
        raise ValueError("A timing fit needs multiple target delays")
    objective = "RMSE" if family == "rmse" else "PairLogit"
    config = {
        "loss_function": objective,
        "iterations": 128,
        "depth": 6,
        "learning_rate": 0.12,
        "random_seed": SEED,
        "thread_count": 8,
        "verbose": False,
        "allow_writing_files": False,
    }
    stats = samples.summary(lag <= samples.horizon)
    stats.update(
        config=config,
        family=family,
        clipped_delay=samples.horizon + 1,
        censored_rows=int((lag == samples.horizon + 1).sum()),
        delay_histogram=np.bincount(lag, minlength=samples.horizon + 2)[1:].tolist(),
    )
    before = perf_counter()
    model: CatBoostRegressor | CatBoostRanker
    if family == "rmse":
        model = CatBoostRegressor(**config)
        model.fit(x, lag)
    else:
        pairs, comparable, tied = _sample_pairs(lag, sizes)
        if not len(pairs):
            raise ValueError("PairLogit needs at least one comparable within-decision pair")
        groups = np.repeat(np.arange(len(sizes)), sizes)
        # Relevance decreases with delay; explicit pairs restrict comparisons to the sampled risk sets.
        pool = Pool(x, label=samples.horizon + 1 - lag, group_id=groups, pairs=pairs)
        model = CatBoostRanker(**config)
        model.fit(pool)
        stats.update(
            pair_limit_per_decision=MAX_PAIRS,
            pair_seed=SEED,
            comparable_pairs=comparable,
            tied_pairs=tied,
            sampled_pairs=len(pairs),
        )
    stats["fit_seconds"] = perf_counter() - before
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(checkpoint))
    return TimingScorer(family, model), stats
