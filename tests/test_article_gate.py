"""Check article-gated priorities, prefix state and independent cache byte accounting."""

from __future__ import annotations

import numpy as np
import pytest

from token_reuse.article_gate import ROW_BYTES, _prepare, _replay, _select, run_gate
from token_reuse.cache import simulate


def test_crossing_batch_uses_last_actual_touch_and_only_completed_train_docs() -> None:
    ids = np.array([0, 2, 0, 4, 2, 7, 0, 4, 2, 9, 9, 9])
    starts = np.array([0, 2, 5, 8])
    trace = _prepare(ids, starts, size=4, fit=2, snapshots={1, 2}, stop=3)
    np.testing.assert_array_equal(trace.rows[0].ids, [0, 2, 4])
    np.testing.assert_array_equal(trace.rows[0].last_documents, [1, 0, 1])
    np.testing.assert_array_equal(trace.rows[1].last_documents, [2, 1, 2, 2])  # IDs 0, 2, 4, 7
    assert trace.rows[1].end_document == 2
    assert trace.fit_documents == 2
    assert not trace.common[7]
    np.testing.assert_array_equal(trace.prior[[0, 2, 4, 7, 9]], [1, 1, 1, 0.5, 0])
    last, recent = trace.snapshots[2]
    assert last[9] == -1
    assert recent[0] == pytest.approx(1 + 2**-0.5)
    assert recent[7] == 1


def test_dynamic_decay_and_bytes_match_existing_replay_with_transformed_scores() -> None:
    ids = np.array([0, 1, 2, 3, 0, 1, 2, 3, 3, 3, 3, 0, 3, 1, 2, 0, 1, 6, 7, 2, 7, 2, 8, 3])
    size, start, stop = 2, 3, len(ids) // 2
    trace = _prepare(ids, np.array([0, 5, 11]), size, fit=2, snapshots={start}, stop=stop)
    # With a zero frozen prior the common decay at decision time preserves ranks.
    trace.prior.fill(0)
    touch = np.zeros(len(trace.prior))
    scores = []
    steps = []
    tokens: list[int] = []
    for step in range(stop):
        touch *= 2**-0.5
        seen = np.unique(ids[step * size : (step + 1) * size])
        touch[seen] += 1.0
        if step >= start:
            scores.extend(touch[seen] * 2 ** (0.5 * step))
            steps.extend([step] * len(seen))
            tokens.extend(seen)
    known = np.isin(np.arange(len(touch)), ids[: start * size])
    reference = simulate(np.array(steps), np.array(tokens), np.array(scores), known, capacity=2, warmup_batches=1)
    actual = _replay(trace, start, stop, 2, (1.0, 1.0), warmup=1)
    for key in ("hits", "requests", "cold_misses", "h2d_bytes", "d2h_bytes", "blocks"):
        assert actual[key] == reference[key]
    assert actual["traffic_bytes"] == (actual["h2d_rows"] + actual["d2h_rows"]) * ROW_BYTES


def test_gate_changes_cache_decision_at_exact_article_boundary() -> None:
    ids = np.array([0, 0, 2, 0, 1, 1])
    trace = _prepare(ids, np.array([0, 4]), size=1, fit=2, snapshots={2}, stop=len(ids))
    trace.prior.fill(0)
    trace.common[:] = False
    base = _replay(trace, 2, 6, 1, (1.0, 1.0), warmup=1)
    grouped = _replay(trace, 2, 6, 1, (0.0, 1.0), warmup=1)
    assert grouped["hits"] == base["hits"] + 1
    assert grouped["h2d_bytes"] == base["h2d_bytes"] - ROW_BYTES
    assert grouped["d2h_bytes"] == base["d2h_bytes"] - ROW_BYTES


def test_selection_and_public_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    grid = {(0.0, 0.0): 10, (0.5, 1.0): 5, (1.0, 0.5): 5, (1.0, 1.0): 10}
    assert _select(grid, uniform=True) == (1.0, 1.0)
    assert _select(grid, uniform=False) == (0.5, 1.0)
    monkeypatch.setattr("token_reuse.article_gate.FIT_STOP", 4)
    monkeypatch.setattr("token_reuse.article_gate.CALIBRATION_STOP", 8)
    monkeypatch.setattr("token_reuse.article_gate.WARMUP", 1)
    monkeypatch.setattr("token_reuse.article_gate.CAPACITIES", (2, 1))
    ids = np.tile(np.arange(5), 4)
    report = run_gate(ids, [1, 3, 6, 11], {"primary": (8, 12), "continuation": (12, 20)}, batch_size=1)
    assert len(report["calibration"]["grid"]) == 9
    for budget in ("2", "1"):
        for policy in ("strong", "uniform", "grouped"):
            record = report["periods"]["primary"][budget][policy]
            assert record["first_measured_batch"] == 9
            assert record["requests"] == 3
            assert record["row_bytes"] == ROW_BYTES
