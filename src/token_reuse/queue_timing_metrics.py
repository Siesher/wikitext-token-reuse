"""Evaluate conditional return scores on the candidates of each cache decision."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score

from .cache import Array, Record


def _pair_counts(early: Array, late: Array) -> tuple[int, int, int]:
    """Count comparable pairs, correct orders and score ties across two known lag strata."""
    later = np.sort(late)
    lower = np.searchsorted(later, early, side="left")
    no_higher = np.searchsorted(later, early, side="right")
    return early.size * later.size, int(lower.sum()), int((no_higher - lower).sum())


def timing_metrics(lags: ArrayLike, group_sizes: ArrayLike, scores: ArrayLike) -> Record:
    """Measure within-decision ordering of return times and pooled binary average precision.

    Args:
        lags: Residual return times in batches. Values 1 through 16 are observed
            first returns. Value 17 denotes no observed return in the next 16 batches.
        group_sizes: Positive lengths of consecutive decision groups in the two row vectors.
        scores: Finite ranking values. A larger score predicts an earlier return.

    Returns:
        Counts of decisions, candidates, observed returns and comparable pairs.
        Concordance pools pairs from the same decision, excluding identical lags,
        and gives half credit to tied scores. Observed-pair concordance restricts this
        comparison to pairs where both tokens returned. Average precision pools candidate rows.
        Either metric is None when its denominator is zero.
    """
    delay, sizes, score = np.asarray(lags), np.asarray(group_sizes), np.asarray(scores)
    if delay.ndim != 1 or score.shape != delay.shape or sizes.ndim != 1:
        raise ValueError("Expected aligned one-dimensional lags and scores, and a vector of decision sizes")
    if delay.size and (delay.dtype.kind not in "iu" or np.any((delay < 1) | (delay > 17))):
        raise ValueError("Residual lags must be integers between 1 and 17")
    if sizes.size and (sizes.dtype.kind not in "iu" or np.any(sizes <= 0)):
        raise ValueError("Each decision must contain a positive integer number of candidates")
    if sum(map(int, sizes)) != delay.size:
        raise ValueError("Decision sizes must cover all candidate rows exactly once")
    if score.dtype.kind not in "iuf" or not np.isfinite(score).all():
        raise ValueError("Scores must be finite real numbers")

    returned_pairs = np.zeros(3, dtype=np.int64)
    returned_vs_absent_pairs = np.zeros(3, dtype=np.int64)
    observed = delay < 17
    start = 0
    for size in sizes:
        stop = start + int(size)
        seen = observed[start:stop]
        group_score = score[start:stop]
        seen_score, seen_lag = group_score[seen], delay[start:stop][seen]
        returned_vs_absent_pairs += _pair_counts(seen_score, group_score[~seen])
        # Every unequal pair of observed returns belongs to its earlier lag stratum.
        for lag in np.unique(seen_lag)[:-1]:
            returned_pairs += _pair_counts(seen_score[seen_lag == lag], seen_score[seen_lag > lag])
        start = stop

    comparable, concordant, tied = map(int, returned_pairs + returned_vs_absent_pairs)
    seen_comparable, seen_concordant, seen_tied = map(int, returned_pairs)
    return {
        "decisions": int(sizes.size),
        "candidate_rows": int(delay.size),
        "positive_rows": int(observed.sum()),
        "informative_pairs": comparable,
        "concordant_pairs": concordant,
        "tied_score_pairs": tied,
        "concordance": (concordant + 0.5 * tied) / comparable if comparable else None,
        "observed_informative_pairs": seen_comparable,
        "observed_pair_concordance": (seen_concordant + 0.5 * seen_tied) / seen_comparable if seen_comparable else None,
        "average_precision": float(average_precision_score(observed, score)) if observed.any() else None,
    }
