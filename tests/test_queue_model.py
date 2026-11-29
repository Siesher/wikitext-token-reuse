"""Verify conditional target alignment and fixed-teacher diagnostics."""

import numpy as np
import pytest

from token_reuse.article_gate import _Batch, _Trace
from token_reuse.queue_model import CandidateSet, diagnose_model, fit_model


def trace_with(events: dict[int, list[int]], length: int) -> _Trace:
    """Build a trace with occasional token visits at chosen absolute batch positions."""
    rows = []
    for step in range(length):
        ids = np.array(events.get(step, [0]), dtype=np.int32)
        rows.append(_Batch(ids, np.zeros(len(ids), dtype=np.int32), 0))
    return _Trace(rows, {}, np.zeros(10), np.zeros(10, dtype=bool), 0)


def test_window_edges_purge_and_future_invariance() -> None:
    # At step 3, queue is [4,5], residual window [6,8]. Another event lies exactly at stop.
    trace = trace_with({3: [4], 5: [6], 6: [1], 8: [2], 9: [3], 11: [5]}, 12)
    samples = CandidateSet(2, 11, horizon=3)
    ids = np.array([1, 2, 3, 4, 5])
    x = np.arange(5)[:, None]
    samples.observe(3, ids, x)
    samples.observe(5, np.array([3, 4]), x[:2])
    samples.observe(6, np.array([3]), x[:1])
    seen, y = samples.labeled_rows(trace)
    assert y.tolist() == [1, 1, 0, 0, 0, 1, 0]
    assert seen[:, 0].tolist() == [0, 1, 2, 3, 4, 0, 1]
    assert samples.summary(y)["purged_candidate_rows"] == 1
    changed = trace_with({3: [4], 5: [6], 6: [1], 8: [2], 9: [3], 11: [1, 2, 3, 4]}, 20)
    np.testing.assert_array_equal(samples.labeled_rows(changed)[1], y)


@pytest.mark.parametrize("visible_step", [4, 5])
def test_visible_candidates_are_rejected(visible_step: int) -> None:
    trace = trace_with({visible_step: [2]}, 9)
    samples = CandidateSet(2, 9, horizon=3)
    samples.observe(3, np.array([2]), np.array([[0.4]]))
    with pytest.raises(ValueError, match="visible queue"):
        samples.labeled_rows(trace)


def test_fit_and_evaluate_on_fixed_teacher_with_heldout_labels() -> None:
    samples = CandidateSet(2, 20, horizon=2)
    ids = np.array([1, 2, 3, 4])
    x = np.column_stack((np.array([1, 1, 0, 0]), np.array([0, 0, 1, 1])))
    trace = trace_with({4: [1, 2], 12: [1, 2]}, 20)
    samples.observe(0, ids, x)
    samples.observe(8, ids, x)
    scorer, training = fit_model(samples, trace)
    assert training["candidate_rows"] == 8
    assert training["positive_fraction"] == 0.5
    evaluation = CandidateSet(2, 30, horizon=2)
    evaluation.observe(20, ids, x)
    later = trace_with({24: [1, 2]}, 30)
    metrics = diagnose_model(evaluation, later, scorer, strong_column=1)
    assert metrics["model_ap"] == 1.0
    assert metrics["control_ap"] == 0.5
    empty = CandidateSet(2, 30, horizon=2)
    assert diagnose_model(empty, later, scorer, strong_column=1)["model_ap"] is None
