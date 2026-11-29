"""Test the public report against a small chronological replay and mutated receipts."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from token_reuse.cache import compare
from token_reuse.data import file_sha
from token_reuse.report import build_report


@pytest.fixture
def experiment(tmp_path: Path) -> tuple[Path, Path, Path]:
    data, scores = tmp_path / "data", tmp_path / "models"
    data.mkdir()
    scores.mkdir()
    n = 300
    batches = np.repeat(np.arange(n, dtype=np.int32) + 500, 2)
    tokens = np.tile([0, 1], n)
    y = (tokens == 0).astype(np.uint8)
    for field, value in {
        "valid_batch": batches,
        "valid_token": tokens,
        "known_before": np.ones(2, dtype=bool),
        "valid_y": y,
    }.items():
        np.save(data / f"{field}.npy", value)
    hashes = {p.name: file_sha(p) for p in data.glob("*.npy")}
    meta = {
        "request": {"source_sha256": ["0" * 64]},
        "provenance": {
            "tokenizer_revision": "f" * 40,
            "full_stream_int32_sha256": "0" * 64,
            "full_batches": 900,
            "discarded_tail_tokens": 0,
            "token_count": 921_600,
            "features": ["count_now", "count_10", "count_100", "count_total", "gap_prev", "gap_mean"],
        },
        "splits": {"valid": {"start_batch": 500, "stop_batch_exclusive": 800, "rows": 600, "positives": 300}},
        "array_sha256": hashes,
    }
    manifest = data / "manifest.json"
    manifest.write_text(json.dumps(meta))
    for method in ("cat6", "cat_shape"):
        pred = y.astype(np.float64)
        if method == "cat6":
            pred[:258] = 1 - pred[:258]
        out = scores / f"{method}_scores.npy"
        np.save(out, pred)
        m = {
            "method": method,
            "ap": average_precision_score(y, pred),
            "fit_seconds": 1.0,
            "parameters": {},
            "seed": 42,
            "prediction_timing": {"mean_us_per_batch": 100},
            "data_manifest_sha256": file_sha(manifest),
            "score_sha256": file_sha(out),
            "alignment_sha256": {k: hashes[k] for k in ("valid_batch.npy", "valid_token.npy")},
            "score_type": "probability",
            "numpy": "test",
            "scikit_learn": "test",
        }
        (scores / f"{method}.json").write_text(json.dumps(m))
    cache = tmp_path / "replay.json"
    cache.write_text(json.dumps(compare(data, scores, ["cat6", "cat_shape"], capacity=1, width=4, warmup_batches=1)))
    return data, scores, cache


def test_report_keeps_classification_and_cache_scopes(experiment: tuple[Path, Path, Path]) -> None:
    report = build_report(*experiment)
    shape = report["shape_comparison"]
    assert report["models"]["cat_shape"]["ap"] == 1
    assert report["models"]["lru"]["ap"] is None
    assert report["models"]["cat6"]["cache"]["requests"] == 598
    assert report["models"]["cat_shape"]["cache"]["traffic_bytes"] == sum(
        b["cat_shape_traffic_bytes"] for b in shape["blocks"]
    )
    assert shape["block_count"] == 3
    assert shape["blocks_with_higher_ap"] == 1
    assert [b["first_batch"] for b in shape["blocks"]] == [501, 629, 757]
    assert all(b["ap_delta"] == 0 for b in shape["blocks"][1:])
    assert str(experiment[0]) not in json.dumps(report)


def test_changed_scores_are_rejected(experiment: tuple[Path, Path, Path]) -> None:
    _, scores, _ = experiment
    path = scores / "cat6_scores.npy"
    np.save(path, np.zeros(600))
    with pytest.raises(ValueError, match="provenance"):
        build_report(*experiment)


def test_changed_block_counts_are_rejected(experiment: tuple[Path, Path, Path]) -> None:
    _, _, cache = experiment
    raw = json.loads(cache.read_text())
    raw["methods"]["cat6"]["blocks"][0]["d2h_bytes"] += 4
    cache.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="accounting"):
        build_report(*experiment)
