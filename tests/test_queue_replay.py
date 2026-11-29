"""Check equal-information queue replay, retention ordering and causal feature histories."""

import numpy as np
import pytest

from token_reuse import article_gate as gate
from token_reuse import loader_queue, queue_replay
from token_reuse.cache import Array
from token_reuse.queue_replay import FEATURES, replay, retention_steps


@pytest.mark.parametrize("depth", [4, 16])
def test_queue_baseline_matches_every_reference_counter(depth: int) -> None:
    ids = np.random.default_rng(42).integers(0, 81, size=4 * 200, dtype=np.int32)
    start, stop = 17, 150
    trace = gate._prepare(ids, np.array([0, 112, 225, 432]), 4, start, {start}, stop + depth)
    following = loader_queue._next_batches(trace, start, stop, depth)

    def forbidden_scorer(_: Array) -> Array:
        raise AssertionError("A zero-weight model must not be scored.")

    for cap in (5, 30):
        ref = loader_queue._replay(trace, following, start, stop, cap, depth, 3)
        result = replay(trace, start, stop, capacity=cap, depth=depth, scorer=forbidden_scorer, warmup=3)
        for key in ref.keys() - {"decision_cpu_us_per_batch"}:
            assert ref[key] == result[key]
        assert sum(result["block_traffic_bytes"]) == ref["traffic_bytes"]
        assert result["predict_us_per_batch"] == 0 and result["scored_candidate_rows"] == 0
        assert result["band_candidate_rows"] > 0


def test_observers_receive_only_unknown_ids_and_cannot_see_later_changes() -> None:
    rows = np.array([[0, 1, 1, 2], [0, 1, 2, 3], [2, 4, 4, 4], [6, 6, 6, 6], [10, 10, 10, 10]])
    seen = []

    def capture(_: int, candidates: Array, x: Array) -> None:
        seen.append((candidates, x))

    for suffix in ([2, 3, 1, 1], [1, 3, 1, 3]):
        rows[-1] = suffix
        trace = gate._prepare(rows.ravel(), np.array([0]), 4, 1, {1}, len(rows))
        replay(trace, 1, 2, depth=2, capacity=2, warmup=0, observer=capture)
    assert len(seen) == 2
    candidates, x = seen[0]
    np.testing.assert_array_equal(candidates, [0, 1, 3])
    np.testing.assert_array_equal(candidates, seen[1][0])
    np.testing.assert_array_equal(x, seen[1][1])
    assert 2 not in candidates
    # Emit contested rows in deterministic baseline order.
    assert np.all(np.diff(x[:, FEATURES.index("gate_score")]) <= 0)


def test_known_returns_win_even_when_more_than_capacity_are_visible() -> None:
    rows = np.array([[0, 1, 1, 2], [0, 1, 2, 3], [2, 3, 3, 3], [2, 3, 1, 1], [0, 0, 2, 3]])
    trace = gate._prepare(rows.ravel(), np.array([0]), 4, 1, {1}, len(rows))

    def forbidden_scorer(_: Array) -> Array:
        raise AssertionError("The capacity cutoff is entirely inside the known queue.")

    result = replay(trace, 1, 3, depth=2, capacity=2, alpha=1, scorer=forbidden_scorer, warmup=1)
    assert result["hits"] == 2 and result["band_candidate_rows"] == 0


def test_hidden_reranking_can_reverse_a_close_decision_without_replacing_visible_ids() -> None:
    # ID 2 is visible and protected. IDs 0 and 1 contest a single remaining slot.
    rows = np.array([[0, 0, 0], [0, 1, 2], [2, 3, 4], [1, 2, 1], [2, 2, 2]])
    trace = gate._prepare(rows.ravel(), np.array([0]), 3, 1, {1}, len(rows))
    control = replay(trace, 1, 4, capacity=2, depth=1, warmup=1)
    hybrid = replay(trace, 1, 4, capacity=2, depth=1, warmup=1, alpha=1, scorer=lambda x: -x[:, -1])
    assert hybrid["hits"] == 3 and control["hits"] == 2
    assert hybrid["h2d_rows"] == control["h2d_rows"] - 1
    assert hybrid["d2h_rows"] == control["d2h_rows"] - 1


def test_nondefault_decay_rebuilds_prefix_and_keeps_exact_control_formula() -> None:
    rows = np.array([[2, 2, 0], [1, 1, 2], [0, 3, 3], [2, 3, 1], [6, 6, 6]])
    trace = gate._prepare(rows.ravel(), np.array([0, 7]), 3, 2, {3}, len(rows))
    captured = []

    def capture(_: int, candidates: Array, x: Array) -> None:
        captured.append((candidates, x))

    replay(
        trace, 3, 4, capacity=1, depth=1, warmup=0, observer=capture, half_life=4, prior_weight=128, article_gate=False
    )
    ids, x = captured[0]
    idx = ids.tolist().index(2)
    activity = 1 + 2 ** (-2 / 4) + 2 ** (-3 / 4)
    assert x[idx, FEATURES.index("decayed_batch_activity")] == pytest.approx(activity)
    assert x[idx, FEATURES.index("cumulative_batch_incidence")] == pytest.approx(3 / 4)
    assert x[idx, FEATURES.index("gate_score")] == pytest.approx(128 + activity)


def test_resident_iterator_and_metrics_match_with_arbitrary_external_cpu_time(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = np.array([[0, 0, 0], [0, 1, 2], [2, 3, 4], [1, 2, 1], [2, 2, 2]])
    trace = gate._prepare(rows.ravel(), np.array([0]), 3, 1, {1}, len(rows))
    clock = [0]

    def increment_clock() -> int:
        clock[0] += 7
        return clock[0]

    def scorer(x: Array) -> Array:
        return -x[:, -1]

    monkeypatch.setattr(queue_replay, "process_time_ns", increment_clock)
    control = replay(trace, 1, 4, depth=1, capacity=2, alpha=1, scorer=scorer, warmup=1)
    steps = retention_steps(trace, 1, 4, depth=1, capacity=2, alpha=1, scorer=scorer, warmup=1)
    resident = next(steps)
    assert set(resident) == {1, 2} and not resident.flags.writeable
    for _ in range(2):
        clock[0] += 99_000_000
        assert len(next(steps)) == 2
    with pytest.raises(StopIteration) as end:
        next(steps)
    assert end.value.value == control
