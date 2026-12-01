"""Contracts for the rare-token ablation under delayed or missing repeat events."""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss

from token_reuse.rare_spelling import _cohort_metrics, _fixed_switch, _rare_rows, spelling_features


def test_spelling_and_utf8_fragments() -> None:
    assert spelling_features(" Abc") == (3, 1, 1, 0, 1, 0, 0, 0, 0)
    assert spelling_features("3…") == (2, 0, 0, 1, 0, 0, 1, 1, 0)
    assert spelling_features("\ufffd") == (1, 0, 0, 0, 0, 0, 0, 1, 1)
    assert spelling_features(" ") == (0, 1, 0, 0, 0, 0, 0, 0, 0)


def test_cohort_filter_and_canonical_order() -> None:
    x = np.zeros((5, 6), dtype=np.float32)
    x[:, 3] = [1, 10, 2, 11, 0]
    x[:, 4:] = np.nan
    rows = {
        "x": x,
        "token": np.array([4, 3, 2, 1, 8]),
        "batch": np.array([2, 2, 1, 1, 4]),
        "y": np.array([0, 1, 0, 0, 1]),
    }
    features, ids, y, order = _rare_rows(rows)
    np.testing.assert_array_equal(order, [2, 1, 0])
    np.testing.assert_array_equal(features[:, 3], [2, 10, 1])
    np.testing.assert_array_equal(ids, [2, 3, 4])
    np.testing.assert_array_equal(y, [0, 1, 0])
    assert np.isnan(features[:, 4:]).all()


def test_singleton_baseline_and_empty_secondary_cohort() -> None:
    result = _cohort_metrics(np.array([1, 0]), np.array([0.3, 0.3]), np.array([0.8, 0.2]))
    assert result["history_ap"] == 0.5
    assert result["delta_ap"] == 0.5
    assert result["delta_brier"] is not None and result["delta_brier"] < 0
    empty = np.array([])
    assert _cohort_metrics(empty, empty, empty)["delta_ap"] is None


def test_switch_substitutes_only_rare_rows_in_the_original_order() -> None:
    labels = np.array([0, 1, 1, 0])
    general = np.array([0.3, 0.6, 0.4, 0.7])
    order = np.array([2, 0])
    report = _fixed_switch(labels, general, order, np.array([0.5, 0.7]), np.array([0.8, 0.2]))
    expected = [0.2, 0.6, 0.8, 0.7]
    metric = report["spelling_switch"]
    assert isinstance(metric, dict)
    assert metric["rare_ap"] == 1
    assert metric["all_ap"] == average_precision_score(labels, expected)
    assert metric["all_brier"] == pytest.approx(brier_score_loss(labels, expected))
    np.testing.assert_array_equal(general, [0.3, 0.6, 0.4, 0.7])
