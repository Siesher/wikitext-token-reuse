"""Check grouped concordance, ties and incomplete-order semantics."""

from typing import Any

import numpy as np
import pytest

from token_reuse.queue_timing_metrics import timing_metrics


def test_censored_ties_and_no_cross_decision_pairs() -> None:
    # First group contributes two concordant, two tied and one reversed pair.
    # Its two censored rows have different scores but an unknown relative return order.
    # Second group contributes one reversed pair, regardless of scores in the first.
    report = timing_metrics([1, 2, 17, 17, 3, 4], [4, 2], [3, 2, 2, 3, 40, 50])
    assert report["decisions"] == 2
    assert report["candidate_rows"] == 6
    assert report["positive_rows"] == 4
    assert report["informative_pairs"] == 6
    assert report["concordant_pairs"] == 2
    assert report["tied_score_pairs"] == 2
    assert report["concordance"] == 0.5
    # Score groups from highest to lowest: 50 (+), 40 (+), 3 (+,-), 2 (+,-).
    assert report["average_precision"] == pytest.approx((1 + 1 + 3 / 4 + 4 / 6) / 4)


def test_order_and_ties_within_groups() -> None:
    lags = np.array([1, 2, 17, 4, 4, 17])
    assert timing_metrics(lags, [3, 3], -lags)["concordance"] == 1
    assert timing_metrics(lags, [3, 3], lags)["concordance"] == 0
    assert timing_metrics(lags, [3, 3], np.zeros(len(lags)))["concordance"] == 0.5


def test_perfect_event_detection_can_reverse_all_observed_return_times() -> None:
    report = timing_metrics([1, 3, 9, 17], [4], [2, 3, 4, 1])
    assert report["average_precision"] == 1
    assert report["concordance"] == 0.5
    assert report["observed_informative_pairs"] == 3
    assert report["observed_pair_concordance"] == 0
    tied = timing_metrics([1, 2, 17], [3], [2, 2, 0])
    assert tied["observed_pair_concordance"] == 0.5


def test_pair_weighting() -> None:
    # Three concordant pairs in the first decision and one reversed pair in the second.
    report = timing_metrics([1, 2, 3, 5, 8], [3, 2], [3, 2, 1, 0, 1])
    assert report["concordance"] == 0.75
    assert report["average_precision"] == 1


def test_no_comparable_pairs_or_observed_returns() -> None:
    assert timing_metrics([], [], [])["concordance"] is None
    report = timing_metrics([17, 17, 17], [2, 1], [3, 4, 5])
    assert report["informative_pairs"] == 0
    assert report["concordance"] is None
    assert report["average_precision"] is None
    assert report["observed_pair_concordance"] is None
    singletons = timing_metrics([2, 17], [1, 1], [1, 0])
    assert singletons["concordance"] is None
    assert singletons["average_precision"] == 1


@pytest.mark.parametrize(
    ("lags", "groups", "scores"),
    [
        ([0], [1], [1]),
        ([18], [1], [1]),
        ([1.5], [1], [1]),
        ([1], [1], [np.nan]),
        ([1], [1], [np.inf]),
        ([1], [2], [1]),
        ([1], [0, 1], [1]),
        ([1], [1.0], [1]),
        ([1], [1], []),
        ([[1]], [1], [1]),
    ],
)
def test_invalid_inputs(lags: list[Any], groups: list[Any], scores: list[Any]) -> None:
    with pytest.raises(ValueError):
        timing_metrics(lags, groups, scores)
