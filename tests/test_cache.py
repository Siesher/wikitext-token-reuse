"""Independent accounting and provenance checks for the causal optimizer-state cache."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from token_reuse.cache import compare, simulate


def test_known_rows_cold_starts_dirty_evictions_and_warmup() -> None:
    batches = np.array([10, 10, 11, 11, 12, 12])
    tokens = np.array([1, 2, 2, 3, 1, 3], dtype=np.uint64)
    scores = np.array([9, 7, 8, 6, 2, 10])
    known = np.array([False, True, False, False])
    for warm, counts in [(0, (6, 1, 2, 3, 4)), (1, (4, 1, 1, 2, 3))]:
        result = simulate(batches, tokens, scores, known, capacity=1, width=4, warmup_batches=warm)
        assert tuple(result[key] for key in ("requests", "hits", "cold_misses", "h2d_rows", "d2h_rows")) == counts
        assert result["h2d_bytes"] == 32 * counts[-2]
        assert result["d2h_bytes"] == 32 * counts[-1]
        assert result["persistent_budget_bytes"] == 32
        assert result["hit_rate"] == counts[1] / counts[0]
        assert result["first_measured_batch"] == 10 + warm
        assert result["stop_batch_exclusive"] == 13
        assert sum(block["traffic_bytes"] for block in result["blocks"]) == result["traffic_bytes"]
    assert known.tolist() == [False, True, False, False]


def test_ties_keep_lower_id_and_resident_priorities_persist() -> None:
    batches = np.array([0, 0, 1, 2])
    tokens = np.array([0, 1, 1, 0])
    result = simulate(batches, tokens, np.array([5, 5, 4, -10]), np.zeros(2, bool), capacity=1, warmup_batches=0)
    assert result["hits"] == 1
    assert result["cold_misses"] == 2
    assert result["h2d_rows"] == 1
    assert result["d2h_rows"] == 2


def test_future_inputs_and_predictions_cannot_change_previous_accounting() -> None:
    batches = np.repeat(np.arange(130), 2)
    tokens = np.tile([1, 2], 130)
    scores = np.arange(len(tokens), dtype=float)
    known = np.zeros(4, bool)
    first = simulate(batches, tokens, scores, known, capacity=1, warmup_batches=0)
    tokens[256:] = [0, 3, 0, 3]
    scores[256:] = -1e9
    other = simulate(batches, tokens, scores, known, capacity=1, warmup_batches=0)
    assert first["blocks"][0] == other["blocks"][0]
    assert first["blocks"][1] != other["blocks"][1]


def test_no_eviction_when_whole_vocabulary_fits() -> None:
    result = simulate(np.array([0, 1]), np.array([0, 0]), np.ones(2), np.zeros(2, bool), capacity=2, warmup_batches=0)
    assert result["traffic_bytes"] == 0
    assert result["hits"] == 1


def test_lru_evicts_the_least_recent_batch_without_prediction_artifacts(tmp_path: Path) -> None:
    for name, values in {
        "valid_batch": np.arange(6),
        "valid_token": np.array([0, 1, 0, 2, 0, 1]),
        "known_before": np.zeros(3, dtype=bool),
    }.items():
        np.save(tmp_path / name, values)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob("*.npy")}
    (tmp_path / "manifest.json").write_text(json.dumps({"array_sha256": hashes}))
    result = compare(tmp_path, tmp_path, ["lru"], capacity=2, warmup_batches=0)["methods"]["lru"]
    assert result["hits"] == 2 and result["cold_misses"] == 3
    assert result["h2d_rows"] == 1 and result["d2h_rows"] == 2


@pytest.mark.parametrize(
    ("batch", "token", "scores", "warmup"),
    [
        ([], [], [], 0),
        ([0, 2], [0, 1], [1, 2], 0),
        ([0, 0], [1, 1], [1, 2], 0),
        ([0, 0], [1, 0], [1, 2], 0),
        ([0, 1], [-1, 1], [1, 2], 0),
        ([0, 1], [0, 1], [1, float("inf")], 0),
        ([0, 1], [0, 1], [1], 0),
        ([0, 1], [0, 1], [1, 2], 2),
    ],
)
def test_rejects_invalid_inputs(batch: list[int], token: list[int], scores: list[float], warmup: int) -> None:
    with pytest.raises(ValueError):
        simulate(np.array(batch), np.array(token), np.array(scores), np.zeros(2, bool), warmup_batches=warmup)


def test_score_and_row_alignment_without_target_file(tmp_path: Path) -> None:
    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    # No labels exist in this fixture. Scores for these IDs must still allow valid cache replay.
    data, models = tmp_path / "data", tmp_path / "models"
    data.mkdir()
    models.mkdir()
    for name, arr in {
        "valid_batch": np.array([5, 5, 6]),
        "valid_token": np.array([0, 1, 0]),
        "known_before": np.zeros(2, bool),
    }.items():
        np.save(data / name, arr)
    hashes = {p.name: digest(p) for p in data.glob("*.npy")}
    (data / "manifest.json").write_text(json.dumps({"array_sha256": hashes}))
    path = models / "cat6_scores.npy"
    np.save(path, np.array([0.8, 0.2, 0.6]))
    metadata: dict[str, Any] = {
        "method": "cat6",
        "alignment_sha256": {key: hashes[key] for key in ("valid_token.npy", "valid_batch.npy")},
        "data_manifest_sha256": digest(data / "manifest.json"),
        "score_sha256": digest(path),
        "prediction_timing": {"mean_us_per_batch": 1.0},
    }

    def publish() -> None:
        (models / "cat6.json").write_text(json.dumps(metadata))

    publish()
    result = compare(data, models, ["cat6"], capacity=1, warmup_batches=0)
    assert result["methods"]["cat6"]["hits"] == 1
    assert result["methods"]["cat6"]["prediction_timing"] == metadata["prediction_timing"]
    lru = result["methods"]["lru"]
    assert lru["policy_kind"] == "simulator_control" and lru["prediction_timing"] is None
    assert lru["hits"] == 1 and "ap" not in lru
    np.save(path, np.array([0.2, 0.8, 0.6]))
    with pytest.raises(ValueError, match="Score digest"):
        compare(data, models, ["cat6"], capacity=1, warmup_batches=0)
    metadata["score_sha256"] = digest(path)
    metadata["alignment_sha256"]["valid_token.npy"] = "0" * 64
    publish()
    with pytest.raises(ValueError, match="alignment mismatch"):
        compare(data, models, ["cat6"], capacity=1, warmup_batches=0)
    metadata["alignment_sha256"]["valid_token.npy"] = hashes["valid_token.npy"]
    metadata["data_manifest_sha256"] = "0" * 64
    publish()
    with pytest.raises(ValueError, match="data manifest"):
        compare(data, models, ["cat6"], capacity=1, warmup_batches=0)


def test_frequency_cache_uses_current_shared_time_denominator(tmp_path: Path) -> None:
    # Count 5 at batch 9 competes with count 5 at batch 10. The lower ID wins the tie,
    # although its normalized score (5/11) is smaller than a stale normalized score (5/10).
    arrays: dict[str, Any] = {
        "valid_batch": np.array([9, 10, 11]),
        "valid_token": np.array([2, 1, 1]),
        "valid_x": np.array([[0, 0, 0, 5, 0, 0], [0, 0, 0, 5, 0, 0], [0, 0, 0, 6, 0, 0]]),
        "known_before": np.ones(3, dtype=bool),
    }
    for name, arr in arrays.items():
        np.save(tmp_path / name, arr)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob("*.npy")}
    (tmp_path / "manifest.json").write_text(json.dumps({"array_sha256": hashes}))
    score = tmp_path / "frequency_scores.npy"
    np.save(score, np.array([0.5, 5 / 11, 0.5]))
    meta = {
        "method": "frequency",
        "alignment_sha256": {k: hashes[k] for k in ("valid_batch.npy", "valid_token.npy")},
        "data_manifest_sha256": hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest(),
        "score_sha256": hashlib.sha256(score.read_bytes()).hexdigest(),
        "prediction_timing": {"mean_us_per_batch": 1.0},
    }
    (tmp_path / "frequency.json").write_text(json.dumps(meta))
    result = compare(tmp_path, tmp_path, ["frequency"], capacity=1, warmup_batches=0, include_lru=False)
    assert result["methods"]["frequency"]["hits"] == 1
    assert "lru" not in result["methods"]
