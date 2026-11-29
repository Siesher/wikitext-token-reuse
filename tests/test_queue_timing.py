"""Test capped residual delays and learned ordering of contested rows."""

from pathlib import Path

import numpy as np
import pytest

from token_reuse.article_gate import _Batch, _Trace
from token_reuse.queue_model import CandidateSet
from token_reuse.queue_timing import TimingScorer, _sample_pairs, fit_timing


def toy() -> tuple[CandidateSet, _Trace]:
    stop = 122
    rows = [_Batch(np.array([0]), np.array([0]), 0) for _ in range(stop)]
    samples = CandidateSet(2, stop, horizon=3)
    ids = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    for t in range(0, 120, 12):
        samples.observe(t, ids, np.array([[1], [2], [3], [4], [4]], dtype=np.float32))
        for lag in (1, 2, 3, 4):
            rows[t + 2 + lag] = _Batch(np.array([lag]), np.array([0]), 0)
    # No full window remains for this final decision.
    samples.observe(118, ids, ids[:, None])
    return samples, _Trace(rows, {}, np.zeros(6), np.zeros(6, dtype=bool), 0)


def test_capped_lag_matches_binary_and_ignores_touches_after_horizon() -> None:
    samples, trace = toy()
    x, lag, sizes = samples.timing_rows(trace)
    old_x, binary = samples.labeled_rows(trace)
    assert sizes.tolist() == [5] * 10
    assert lag.tolist() == [1, 2, 3, 4, 4] * 10
    assert binary.tolist() == [1, 1, 1, 0, 0] * 10
    np.testing.assert_array_equal(x, old_x)
    assert samples.summary(binary)["purged_candidate_rows"] == 5
    trace.rows[6] = _Batch(np.array([5]), np.array([0]), 0)
    np.testing.assert_array_equal(samples.timing_rows(trace)[1], lag)


def test_pairs_preserve_decisions_skip_ties_and_sample_without_replacement() -> None:
    lag = np.r_[np.tile([1, 2, 17, 17], 15), [17, 17, 1]]
    pairs, comparable, tied = _sample_pairs(lag, np.array([60, 3]))
    assert comparable + tied == 60 * 59 // 2 + 3
    assert tied == 2 * 15 * 14 // 2 + 30 * 29 // 2 + 1
    assert len(pairs) == 64 + 2
    assert len(np.unique(pairs, axis=0)) == len(pairs)
    assert np.all((pairs[:, 0] < 60) == (pairs[:, 1] < 60))
    assert np.all(lag[pairs[:, 0]] < lag[pairs[:, 1]])
    np.testing.assert_array_equal(pairs, _sample_pairs(lag, np.array([60, 3]))[0])


@pytest.mark.parametrize("family", ["rmse", "pairlogit"])
def test_native_roundtrip_and_urgency_direction(family: str, tmp_path: Path) -> None:
    samples, trace = toy()
    path = tmp_path / "models" / "timing.cbm"
    scorer, receipt = fit_timing(samples, trace, family, path)
    xs = np.arange(1, 5, dtype=np.float32)[:, None]
    scores = scorer(xs)
    assert np.all(np.diff(scores) < 0)
    np.testing.assert_array_equal(TimingScorer.load(family, path)(xs), scores)
    assert receipt["censored_rows"] == 20
    assert receipt["delay_histogram"] == [10, 10, 10, 20]
    assert receipt["config"]["iterations"] == 128
    if family == "pairlogit":
        assert receipt["sampled_pairs"] == 90
        assert receipt["tied_pairs"] == 10
