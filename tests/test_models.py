"""Model-input, split-integrity and end-to-end prediction contracts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from token_reuse.models import METHODS, train_models, tree_input


def save_partition(path: Path, name: str, first_batch: int, groups: int) -> None:
    """Construct aligned observations with both recurrence classes and first-seen intervals."""
    rng = np.random.default_rng(42 + first_batch)
    n = groups * 8
    history = rng.binomial(1, 0.05, (n, 100)).astype(np.uint16)
    history[:, -1] = rng.integers(1, 4, n)
    active = history.astype(bool).sum(axis=1)
    current = history[:, -1]
    total = history.sum(axis=1)
    x = np.column_stack((current, history[:, -10:].sum(axis=1), total, total + active, active, active / 2)).astype(
        np.float32
    )
    x[::8, 4:] = np.nan
    binary = (active % 2).astype(np.uint8)
    batches = np.repeat(np.arange(first_batch, first_batch + groups, dtype=np.int32), 8)
    tokens = np.tile(np.arange(8, dtype=np.int32), groups)
    for field, data in (("x", x), ("h", history), ("y", binary), ("batch", batches), ("token", tokens)):
        np.save(path / f"{name}_{field}.npy", data, allow_pickle=False)


def test_shape_separates_spread_and_burst_with_equal_window_count() -> None:
    h = np.zeros((3, 100), dtype=np.uint16)
    h[0, [0, 25, 50, 99]] = 1
    h[1, [96, 97, 98, 99]] = 1
    h[2, 99] = 4
    x = np.zeros((3, 6), dtype=np.float32)
    full = tree_input(x, h, "cat106")
    assert np.array_equal(full[:, 6:], h)
    model_input = tree_input(x, h, "cat_shape")
    assert model_input.shape == (3, 12)
    assert np.array_equal(model_input[:, :6], tree_input(x, h, "cat6"))
    np.testing.assert_allclose(model_input[:, 6:8], [[4, 4], [4, 4], [1, 1]])
    assert model_input[0, 8] < model_input[1, 8] < model_input[2, 8]
    np.testing.assert_array_equal(model_input[:, 9], [99, 3, 0])
    np.testing.assert_allclose(model_input[:, -2:], np.array([[0.25, 0.25], [0.0, 1.0], [0.0, 1.0]]))


def test_end_to_end_models_and_prediction_provenance(tmp_path: Path) -> None:
    save_partition(tmp_path, "train", 99, 24)
    save_partition(tmp_path, "valid", 223, 8)
    methods = [m for m in METHODS if m != "transformer"]
    out = tmp_path / "scores"
    receipt = train_models(tmp_path, out, methods, threads=2)
    y = np.load(tmp_path / "valid_y.npy")
    x = np.load(tmp_path / "valid_x.npy")
    batch = np.load(tmp_path / "valid_batch.npy")
    for name in methods:
        score_path = out / f"{name}_scores.npy"
        scores = np.load(score_path)
        meta = json.loads((out / f"{name}.json").read_text())
        assert meta == receipt[name]
        assert meta["method"] == name and scores.shape == y.shape
        assert meta["ap"] == pytest.approx(average_precision_score(y, scores))
        assert meta["prediction_timing"]["batches"] == 8
        assert meta["score_sha256"] == hashlib.sha256(score_path.read_bytes()).hexdigest()
        for key in ("valid_token.npy", "valid_batch.npy"):
            assert meta["alignment_sha256"][key] == hashlib.sha256((tmp_path / key).read_bytes()).hexdigest()
    np.testing.assert_allclose(np.load(out / "frequency_scores.npy"), x[:, 3] / (batch + 1))
    np.testing.assert_array_equal(np.load(out / "freq100_scores.npy"), x[:, 2])
    recency = np.load(out / "recency_scores.npy")
    assert max(recency[np.isnan(x[:, 4])]) < min(recency[~np.isnan(x[:, 4])])


def test_reject_overlapping_label_windows(tmp_path: Path) -> None:
    save_partition(tmp_path, "train", 99, 8)
    save_partition(tmp_path, "valid", 206, 4)
    with pytest.raises(ValueError, match="overlap"):
        train_models(tmp_path, tmp_path / "scores", ["frequency"])


def test_transformer_trains_and_scores_on_cpu(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    save_partition(tmp_path, "train", 99, 8)
    save_partition(tmp_path, "valid", 207, 4)
    out = tmp_path / "models"
    row = train_models(tmp_path, out, ["transformer"], device="cpu", threads=1, epochs=1, batch_size=16)["transformer"]
    scores = np.load(out / "transformer_scores.npy")
    assert np.all((scores >= 0) & (scores <= 1))
    assert row["parameters"]["optimizer_steps"] == 4
    assert row["parameters"]["trainable_parameters"] > 0 and row["prediction_timing"]["batches"] == 4
    assert (out / "transformer.pt").stat().st_size > 0
