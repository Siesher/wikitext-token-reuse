"""Verify exact zero-update scheduling and bounded access to the loader queue."""

from pathlib import Path

import numpy as np
import pytest

from token_reuse.catchup import POLICIES, Requests, _allocate, short_plans, simulate
from token_reuse.data import file_sha


def fixture(rows: list[list[int]]) -> Requests:
    """Make a chronological request trace with constant features per token."""
    ids = np.concatenate(rows).astype(np.int32)
    offsets = np.r_[0, np.cumsum([len(x) for x in rows])]
    return Requests(ids, (ids + 1).astype(float), (ids + 1) / 8, offsets, 9000, 8)


def adam(state: np.ndarray, step: int, gradient: float) -> None:
    """Apply one scalar AdamW update using its original global bias-correction step."""
    weight, moment, var = state
    moment = 0.9 * moment + 0.1 * gradient
    var = 0.999 * var + 0.001 * gradient**2
    weight = 0.999 * weight - 0.01 * (moment / (1 - 0.9**step)) / (np.sqrt(var / (1 - 0.999**step)) + 1e-8)
    state[:] = [weight, moment, var]


@pytest.mark.parametrize("policy", POLICIES)
def test_scheduled_updates_equal_dense_optimizer_and_keep_work_budget(tmp_path: Path, policy: str) -> None:
    rows = [[0, 1, 2], [3], [3], [4], [3], [2], [4], [0, 1, 2], [0], [3], [7], [6], [1], [4]]
    trace = fixture(rows)
    path = tmp_path / "plan.npz"
    stats = simulate(trace, 9000, 10, 2, 3, policy, path)
    initial = np.zeros((8, 3))
    initial[:, 0] = np.arange(8) * 0.1 + 0.5
    full, deferred = initial.copy(), initial.copy()
    cursor = np.zeros(8, np.int32)
    with np.load(path) as plan:
        for i in range(10):
            step = i + 1
            begin, end = plan["request_offsets"][i : i + 2]
            requested = plan["request_ids"][begin:end]
            np.testing.assert_array_equal(requested, rows[i])
            for idx in range(8):
                grad = full[idx, 0] * step if idx in requested else 0
                adam(full[idx], step, grad)
            for idx in requested:
                for zero in range(cursor[idx] + 1, step):
                    adam(deferred[idx], zero, 0.0)
                adam(deferred[idx], step, deferred[idx, 0] * step)
                cursor[idx] = step
            np.testing.assert_array_equal(deferred[requested], full[requested])
            a, b = plan["background_offsets"][i : i + 2]
            ids, paid = plan["background_ids"][a:b], plan["background_steps"][a:b]
            assert len(np.unique(ids)) == len(ids)
            assert paid.sum() <= 3
            for idx, n in zip(ids, paid, strict=True):
                assert 0 < cursor[idx] and 0 < n <= step - cursor[idx]
                for zero in range(cursor[idx] + 1, cursor[idx] + n + 1):
                    adam(deferred[idx], zero, 0.0)
                cursor[idx] += n
    for idx in range(8):
        for zero in range(cursor[idx] + 1, 11):
            adam(deferred[idx], zero, 0.0)
    np.testing.assert_array_equal(deferred, full)
    # Row 4 first appears in the measured interval at local step 4, with three pending weight decays.
    assert stats["first_touch_requests"] == 1
    assert stats["first_touch_exact_decay_row_steps"]["sum"] == 3
    assert stats["background_paid_whole_episode"] == (
        stats["background_used_whole_episode"] + stats["background_still_unused_at_end_whole_episode"]
    )


def test_allocate_partial_row_boundary() -> None:
    ids = np.arange(3)
    debt = np.array([3, 5, 2])
    for budget, expected in ((0, []), (3, [3]), (5, [3, 2]), (10, [3, 5, 2]), (20, [3, 5, 2])):
        rows, actual = _allocate(ids, debt, budget)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(rows, ids[: len(expected)])


def test_service_plan_does_not_consult_after_the_four_visible_batches(tmp_path: Path) -> None:
    rows = [[0, 1], [2], [2], [2], [2], [1], [0], [3], [4], [5], [6], [7]]
    base = fixture(rows)
    changed = fixture([*rows[:6], *[[7]] * 6])
    decisions = []
    for i, trace in enumerate((base, changed)):
        file = tmp_path / f"{i}.npz"
        simulate(trace, 9000, 2, 0, 10, "cat6", file)
        with np.load(file) as plan:
            decisions.append((plan["background_ids"], plan["background_steps"]))
    for left, right in zip(*decisions, strict=True):
        np.testing.assert_array_equal(left, right)


def test_reject_incomplete_queue_or_invalid_setting() -> None:
    trace = fixture([[0]] * 6)
    with pytest.raises(ValueError, match="outside"):
        simulate(trace, 9000, 3, 0, 1, "queue")
    with pytest.raises(ValueError, match="budget"):
        simulate(trace, 9000, 2, 0, -1, "rule")


def test_short_plan_manifest_covers_primary_and_contention_receipts(tmp_path: Path) -> None:
    trace = fixture([[0, 1], [2], [3], [0, 1], [2], [4], [3], [1]])
    report = short_plans(trace, tmp_path, {"A": 9000}, 4, 1)
    for folder, budget in (("", 8192), ("tight/", 2048)):
        arms = report["measured_work_by_budget"][str(budget)]["A"]
        for policy in POLICIES:
            relative = f"{folder}A-{policy}.npz"
            row = arms[policy]
            assert report["sha256"][relative] == file_sha(tmp_path / relative)
            assert row["first_touch_exact_decay_row_steps"]["sum"] == 3
            assert row["background_row_steps_measured"] == (
                row["background_queue_row_steps_measured"] + row["background_speculative_row_steps_measured"]
            )
        assert arms["none"]["repeat_demand_row_steps"]["sum"] == 4
        assert arms["queue"]["repeat_demand_row_steps"]["sum"] == 0
