"""Check dirty host-tier accounting and causal visibility at the eviction boundary."""

import numpy as np
import pytest

from token_reuse.host_tier import ROW_BYTES, Trace, replay


def example() -> Trace:
    """Supply one on-disk input, two uninitialized optimizer rows and simultaneous requests."""
    return Trace.from_arrays(
        np.array([10, 10, 11, 12, 12, 13]),
        np.array([0, 1, 1, 1, 2, 2]),
        np.array([0.9, 0.1, 0.1, 0.1, 0.9, 0.9]),
        np.array([3, 1, 2, 3, 1, 2]),
        np.array([True, False, False]),
    )


def test_known_cold_dirty_bypass_and_resume() -> None:
    result, plan = replay(example(), 1, "lru", warm=1, depth=0)
    assert plan["initial_ids"].tolist() == [0, 1]
    assert plan["initial_residents"].tolist() == [0]
    assert plan["batch_ids"].tolist() == [11, 12, 13]
    assert plan["read_ids"].tolist() == [1, 2]
    assert plan["read_offsets"].tolist() == [0, 1, 1, 2]
    assert plan["write_ids"].tolist() == [0, 2, 1]
    assert plan["write_offsets"].tolist() == [0, 1, 2, 3]
    assert plan["request_offsets"].tolist() == [0, 1, 3, 4]
    assert result["hits"] == 1
    assert result["first_touch_initializations"] == 1
    assert result["traffic_bytes"] == 5 * ROW_BYTES


def test_queue_takes_priority_over_scores_and_uses_same_tail_as_lru() -> None:
    q, known = replay(example(), 1, "cat6", warm=0, depth=1)
    demand, blind = replay(example(), 1, "demand_lru", warm=0, depth=1)
    assert np.array_equal(known["batch_ids"], blind["batch_ids"])
    assert known["write_ids"][0] == 0
    assert blind["write_ids"][0] == 1
    assert q["hits"] == demand["hits"] + 1
    assert q["queue_batches"] == 1
    assert demand["queue_batches"] == 0


def test_empty_measurement_rejected() -> None:
    with pytest.raises(ValueError, match="episode"):
        replay(example(), 1, "lru", warm=3, depth=1)
