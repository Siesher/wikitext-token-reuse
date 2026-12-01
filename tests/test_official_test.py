"""Contract checks for the official holdout's short, autonomous history."""

from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture
def final(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    return import_module("evaluate_official_test")


def test_official_windows_share_causal_features_but_follow_future_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, final: ModuleType
) -> None:
    raw = tmp_path / "test.parquet"
    pq.write_table(pa.table({"text": ["Example\n", "   "]}), raw)
    monkeypatch.setattr(final, "asset", lambda *args: raw)
    tokens = np.zeros(201 * 1024 + 13, dtype=np.int32)
    tokens[99 * 1024 : 99 * 1024 + 2] = [17, 18]
    tokens[199 * 1024], tokens[200 * 1024] = 17, 18
    monkeypatch.setattr(final, "encode_document_rows", lambda *_: (tokens, np.empty(0, dtype=np.int64)))
    first, source = final.official_rows(tmp_path)
    assert source["discarded_tail_tokens"] == 13 and source["nonblank_rows"] == 1
    assert np.array_equal(np.unique(first["batch"][first["batch"] >= final.START]), [99, 100])
    assert not first["known_before"].any()
    queried = (first["batch"] == 99) & (first["token"] != 0)
    assert first["y"][queried].tolist() == [1, 0]
    tokens[199 * 1024], tokens[200 * 1024] = 18, 17
    second, _ = final.official_rows(tmp_path)
    np.testing.assert_equal(first["x"], second["x"])
    assert second["y"][queried].tolist() == [0, 1]


def test_empty_cohort_and_rule_without_probability(final: ModuleType) -> None:
    y = np.array([0, 1], dtype=np.uint8)
    scores = {"frequency": np.array([2.0, 3.0]), "article": np.array([0.6, 0.4])}
    empty = final.slice_metrics(y, scores, np.array([False, False]))
    assert empty["prevalence"] is None and empty["models"]["article"]["ap"] is None
    both = final.slice_metrics(y, scores, np.array([True, True]))
    assert both["models"]["frequency"] == {"ap": 1.0, "brier": None}
    assert both["models"]["article"]["false_positives"] == both["models"]["article"]["false_negatives"] == 1
