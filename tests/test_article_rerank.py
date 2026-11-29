"""Verify that reranking changes only permitted cache decisions and labels stay within training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from token_reuse import article_rerank as rerank
from token_reuse.article_gate import _prepare, _replay
from token_reuse.data import file_sha


def test_rank_blending_respects_ties_and_original_order() -> None:
    strong = np.array([5, 5, 4, 1])
    learned = np.array([0.3, 0.1, 0.5, 0.3])
    np.testing.assert_array_equal(rerank._blend(strong, learned, 0.0), [0, 1, 2, 3])
    np.testing.assert_array_equal(rerank._blend(strong, learned, 1.0), [2, 0, 3, 1])
    np.testing.assert_allclose(rerank._percentiles(np.array([0, 0, 1, 2])), [0.375, 0.375, 0.75, 1])


def test_no_ml_matches_existing_zero_gate_and_receives_no_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rerank, "CAPACITY", 4)
    monkeypatch.setattr(rerank, "BAND", 2)
    ids = np.random.default_rng(42).integers(0, 12, 140)
    trace = _prepare(ids, np.array([0, 8, 16, 19, 40, 60]), 4, 3, {4}, 35)
    documents = np.zeros(len(trace.prior))
    base = _replay(trace, 4, 35, 4, (0, 0), 3)

    def forbidden(x: np.ndarray) -> np.ndarray:
        raise AssertionError("Alpha zero must not invoke the learned policy")

    actual = rerank._run_period(trace, documents, 4, 35, 3, scorer=forbidden, alpha=0.0)
    for key in ("requests", "hits", "cold_misses", "d2h_bytes", "h2d_bytes", "blocks"):
        assert actual[key] == base[key]
    assert actual["scored_candidate_rows"] == 0
    assert actual["predict_us_per_batch"] == 0.0
    active = rerank._run_period(trace, documents, 4, 35, 3, scorer=lambda x: -x[:, -1], alpha=1.0)
    assert 0 < active["scored_candidate_rows"] <= 2 * rerank.BAND * active["measured_batches"]


def test_labels_exclude_current_batch_and_reject_censored_window() -> None:
    ids = np.array([3, 0, 1, 0, 0, 2, 3, 0, 1, 2])
    trace = _prepare(ids, np.array([0]), 1, 1, {1}, 10)
    candidates = np.array([1, 2, 3])
    feature = np.zeros((3, len(rerank.FEATURES)))
    y = rerank._labels([(1, candidates, feature)], trace, 6)
    np.testing.assert_array_equal(y, [1, 1, 0])
    with pytest.raises(ValueError, match="Incomplete training horizon"):
        rerank._labels([(2, candidates, feature)], trace, 6)


def test_public_pipeline_saves_checkpoint_before_evaluation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name, value in (
        ("TRAIN_START", 6),
        ("TRAIN_STOP", 40),
        ("TUNE_START", 41),
        ("TUNE_STOP", 60),
        ("WARMUP", 2),
        ("CAPACITY", 5),
        ("BAND", 2),
    ):
        monkeypatch.setattr(rerank, name, value)
    ids = np.random.default_rng(42).integers(0, 24, 4 * 100)
    checkpoint = tmp_path / "model.cbm"
    out = rerank.run_rerank(
        ids, np.arange(0, len(ids), 12), {"late": (60, 90)}, batch_size=4, checkpoint_path=checkpoint
    )
    assert out["training"]["checkpoint_sha256"] == file_sha(checkpoint)
    assert 0 < out["training"]["positive_rows"] < out["training"]["candidate_rows"]
    assert out["periods"]["late"]["hybrid"]["requests"] == out["periods"]["late"]["control"]["requests"]
    grid = out["calibration"]["grid"]
    assert out["selected_alpha"] == min(grid, key=lambda row: (row["traffic_bytes"], row["alpha"]))["alpha"]
    json.dumps(out, allow_nan=False)
