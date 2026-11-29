"""Check the extra offline window and a traffic gain inside the contested band."""

import numpy as np
import pytest

from token_reuse.article_gate import _prepare
from token_reuse.article_rerank import _blend
from token_reuse.queue_oracle import TAIL_BATCHES, _tail_scores, band_oracle
from token_reuse.queue_replay import replay


def test_tail_starts_after_queue_and_breaks_ties_in_control_order() -> None:
    depth, step = 2, 2
    rows = np.full((23, 2), 7)
    rows[step + depth] = [0, 7]
    rows[step + depth + 1] = [1, 2]
    rows[step + depth + 4] = [3, 2]
    rows[step + depth + TAIL_BATCHES] = [4, 3]
    rows[step + depth + TAIL_BATCHES + 1] = [5, 6]
    trace = _prepare(rows.ravel(), np.array([0]), 2, step, {step}, len(rows))
    ids = np.array([6, 4, 2, 5, 3, 1, 0])
    scratch = np.full(len(trace.prior), 255, dtype=np.uint8)
    scores = _tail_scores(trace, step, depth, ids, scratch)
    np.testing.assert_array_equal(scores, [0, 1, 16, 0, 13, 16, 0])
    order = _blend(np.arange(len(ids), 0, -1), scores, alpha=1.0)
    np.testing.assert_array_equal(ids[order], [2, 1, 3, 4, 6, 5, 0])
    flags = _tail_scores(trace, step, depth, ids, scratch, return_flag_only=True)
    np.testing.assert_array_equal(flags, [0, 1, 1, 0, 1, 1, 0])
    flag_order = _blend(np.arange(len(ids), 0, -1), flags, alpha=1.0)
    np.testing.assert_array_equal(ids[flag_order], [4, 2, 3, 1, 6, 5, 0])
    with pytest.raises(ValueError, match="complete 16-batch tail"):
        band_oracle(trace, step, 6, depth=depth, capacity=2, rule={}, warmup=0)


def test_offline_tail_can_save_one_reload_and_write() -> None:
    head = np.array([[0, 0, 0], [0, 1, 2], [2, 3, 4], [1, 2, 1], [2, 2, 2]])
    rows = np.vstack((head, np.full((TAIL_BATCHES, 3), 2)))
    trace = _prepare(rows.ravel(), np.array([0]), 3, 1, {1}, len(rows))
    control = replay(trace, 1, 4, depth=1, capacity=2, warmup=1)
    observed = band_oracle(trace, 1, 4, depth=1, capacity=2, rule={}, warmup=1)
    assert observed["hits"] == control["hits"] + 1
    assert observed["h2d_rows"] == control["h2d_rows"] - 1
    assert observed["d2h_rows"] == control["d2h_rows"] - 1
    assert sum(observed["block_traffic_bytes"]) == observed["traffic_bytes"]


def test_binary_tail_ties_two_returns_that_exact_timing_separates() -> None:
    head = np.array([[1, 1], [1, 2], [3, 3], [2, 2], [0, 0], [1, 1]])
    rows = np.vstack((head, np.full((TAIL_BATCHES, 2), 3)))
    trace = _prepare(rows.ravel(), np.array([0]), 2, 1, {1}, len(rows))
    # At step 1 both 1 and 2 return beyond the queue. Control favors 1; 2 returns first.
    flags = band_oracle(trace, 1, 4, depth=1, capacity=1, rule={}, warmup=0, return_flag_only=True)
    exact = band_oracle(trace, 1, 4, depth=1, capacity=1, rule={}, warmup=0)
    assert flags["hits"] == 0
    assert exact["hits"] == 1
