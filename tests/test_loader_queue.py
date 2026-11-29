"""Check the loader visibility limit, fallback parity and simulated transfer accounting."""

import numpy as np
import pytest

from token_reuse import article_gate as gate
from token_reuse import loader_queue as queue


def test_zero_depth_matches_uniform_gate_for_every_measured_prefix() -> None:
    rng = np.random.default_rng(42)
    ids = rng.integers(0, 12, 120, dtype=np.int32)
    start, stop, warmup = 5, 20, 3
    trace = gate._prepare(ids, np.array([0, 7, 26, 31, 62, 71]), 4, 4, {start}, stop + 6)
    following = queue._next_batches(trace, start, stop, 6)
    for end in range(start + warmup + 1, stop + 1):
        expected = gate._replay(trace, start, end, 4, (0.0, 0.0), warmup)
        result = queue._replay(trace, following, start, end, 4, 0, warmup)
        for key in result.keys() - {"decision_cpu_us_per_batch"}:
            assert result[key] == expected[key]


def test_retention_sees_only_queue_and_orders_equal_times_by_fallback_then_id() -> None:
    # One ID is seen at the last visible batch; changing later IDs must not affect retention.
    prefix = [0, 1, 2, 3, 8, 8, 8, 8, 4, 4, 4, 4, 2, 2, 2, 2]
    first = np.array(prefix + [0, 1, 3, 0, 3, 3, 0, 0])
    second = np.array(prefix + [2, 2, 2, 2, 1, 1, 1, 1])
    pool = np.arange(4)
    priority = np.array([0.5, 0.5, 0.1, 0.8])
    for stream in (first, second):
        trace = gate._prepare(stream, np.array([0]), 4, 1, {0}, 6)
        following = queue._next_batches(trace, 0, 1, 5)
        next_batch = np.full(len(trace.prior), 6)
        next_batch[pool] = following[0]
        np.testing.assert_array_equal(queue._retain(pool, priority, next_batch, 0, 3, 3), [2, 3, 0])
        np.testing.assert_array_equal(queue._retain(pool, priority, next_batch, 0, 2, 3), [3, 0, 1])
    # If two known IDs share the same return batch, priority, then the ID, break the tie.
    tied = np.full(4, 2)
    np.testing.assert_array_equal(queue._retain(pool, priority, tied, 0, 2, 3), [3, 0, 1])


def test_one_visible_batch_can_save_a_read_and_a_write() -> None:
    ids = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 1], [1, 1], [1, 1]]).ravel()
    # An earlier touch of 1 puts its optimizer state on the host before measurement.
    ids[:2] = [1, 0]
    trace = gate._prepare(ids, np.array([0]), 2, 4, {4}, 7)
    following = queue._next_batches(trace, 4, 6, 1)
    zero = queue._replay(trace, following, 4, 6, 1, 0, 1)
    one = queue._replay(trace, following, 4, 6, 1, 1, 1)
    assert one["hits"] == 1 and zero["hits"] == 0
    assert zero["traffic_bytes"] - one["traffic_bytes"] == 2 * gate.ROW_BYTES


def test_public_output_uses_full_queue_and_requires_available_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gate, "FIT_STOP", 3)
    monkeypatch.setattr(gate, "CALIBRATION_STOP", 5)
    monkeypatch.setattr(gate, "WARMUP", 2)
    monkeypatch.setattr(gate, "CAPACITIES", (2, 1))
    stream = np.tile(np.arange(5, dtype=np.uint64), 50)
    report = queue.run_queue(stream, [15, 31], {"primary": (5, 9), "continuation": (9, 25)}, batch_size=2)
    assert report["capacity_rows"] == 2
    assert report["queue_payload_bytes_int32"]["100"] == 800
    assert report["periods"]["primary"]["measured_batches"] == 2
    assert set(report["periods"]["continuation"]["depths"]) == {"0", "1", "4", "16", "100"}
    large = queue.run_queue(stream, [15, 31], {"continuation": (9, 25)}, batch_size=2, capacity=5)
    assert large["persistent_budget_bytes"] == 5 * gate.ROW_BYTES
    assert (
        large["periods"]["continuation"]["depths"]["0"]["traffic_bytes"]
        < (report["periods"]["continuation"]["depths"]["0"]["traffic_bytes"])
    )
    with pytest.raises(ValueError, match="complete future queue"):
        queue.run_queue(stream[:-1], [0], {"continuation": (9, 25)}, batch_size=2)


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_invalid_capacity_is_rejected(capacity: int) -> None:
    with pytest.raises(ValueError, match="capacity must be a positive integer"):
        queue.run_queue([1], [], {}, batch_size=1, capacity=capacity)
