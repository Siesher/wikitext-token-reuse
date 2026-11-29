"""Check time windows, unique-token observations and atomic corpus preparation."""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from token_reuse import data


def tokenizer_fixture() -> Tokenizer:
    tokenizer = Tokenizer(WordLevel(vocab={"<unk>": 0, "a": 1, "b": 2, "c": 3}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    return tokenizer


def test_observation_arrays_match_direct_windows(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    blocks = rng.integers(0, 12, size=(800, 4), dtype=np.int32)
    blocks[99, :2] = 12
    blocks[199, 0] = 12
    blocks[300, 0] = 12
    blocks[640, 0] = 13
    bounds = data.split_bounds(len(blocks))
    stats = data.write_arrays(np.r_[blocks.ravel(), 15], tmp_path, batch_size=4, vocab=16)
    counters = np.stack([np.bincount(row, minlength=16) for row in blocks])
    known = np.load(tmp_path / "known_before.npy")
    assert np.array_equal(known, counters[:640].any(axis=0))
    assert bounds == {"train": (99, 540), "valid": (640, 700)}
    assert stats["train"]["stop_batch_exclusive"] - 1 + 100 < stats["valid"]["start_batch"]
    for split, (start, stop) in bounds.items():
        batch, token, x, h, y = (
            np.load(tmp_path / f"{split}_{field}.npy") for field in ("batch", "token", "x", "h", "y")
        )
        exp_batch, exp_token = np.nonzero(counters[start:stop])
        assert np.array_equal(batch, exp_batch + start)
        assert np.array_equal(token, exp_token)
        assert stats[split]["positives"] == int(y.sum())
        assert np.all(x[:, 2] == h.sum(1))
        for i, (t, k) in enumerate(zip(batch, token, strict=True)):
            active = np.flatnonzero(counters[: t + 1, k])
            gaps = np.diff(active)
            expected = [
                counters[t, k],
                counters[t - 9 : t + 1, k].sum(),
                counters[t - 99 : t + 1, k].sum(),
                counters[: t + 1, k].sum(),
                gaps[-1] if len(gaps) else np.nan,
                gaps.mean() if len(gaps) else np.nan,
            ]
            np.testing.assert_allclose(x[i], expected, rtol=1e-6, equal_nan=True)
            assert np.array_equal(h[i], counters[t - 99 : t + 1, k])
            assert bool(y[i]) == bool(counters[t + 1 : t + 101, k].any())
        if split == "train":
            assert y[(batch == 99) & (token == 12)].item() == 1
            assert y[(batch == 199) & (token == 12)].item() == 0


def test_parquet_preserves_order_whitespace_and_skips_blanks(tmp_path: Path) -> None:
    pq.write_table(pa.table({"text": ["\n", " b  \n", None]}), tmp_path / "train-2.parquet")
    pq.write_table(pa.table({"text": [None, "a\n\n", " \t "]}), tmp_path / "train-1.parquet")
    pq.write_table(pa.table({"text": ["excluded"]}), tmp_path / "test.parquet")
    files = data.parquet_files(tmp_path)
    items, audit = data.read_rows(files, 2)
    assert items == ["a", " b  "]
    assert audit == {"scanned_rows": 5, "null_rows": 1, "blank_rows": 2}
    with pytest.raises(ValueError, match="found 2"):
        data.read_rows(files, 3)
    pq.write_table(pa.table({"other": ["x"]}), tmp_path / "wrong.parquet")
    with pytest.raises(ValueError, match="text column"):
        data.read_rows([tmp_path / "wrong.parquet"], 1)


def test_atomic_prepare_and_offline_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer_fixture().save(str(tokenizer))
    monkeypatch.setattr(data, "TOKENIZER_SHA", data.file_sha(tokenizer))
    source = tmp_path / "train.parquet"
    pq.write_table(pa.table({"text": ["a b c a b c"] * 90}), source)
    output = tmp_path / "prepared"
    prepare_fixture = partial(
        data.prepare,
        output,
        parquet=source,
        tokenizer_json=tokenizer,
        rows=80,
        batch_size=2,
        horizon=10,
        train_fraction=0.7,
    )
    manifest = prepare_fixture()
    assert manifest["provenance"]["full_batches"] == 240
    assert set(manifest["array_sha256"]) == data.EXPECTED_FILES
    assert prepare_fixture() == manifest
    with pytest.raises(ValueError, match="Different preparation"):
        data.prepare(output, parquet=source, tokenizer_json=tokenizer, rows=60, batch_size=2, horizon=10)
    (output / "valid_y.npy").write_bytes(b"corruption")
    with pytest.raises(ValueError, match="content hash"):
        prepare_fixture()


def test_invalid_asset_is_never_published(tmp_path: Path) -> None:
    source = tmp_path / "payload"
    source.write_bytes(b"official")
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="checksum"):
        data.asset(cache, "copy", source.as_uri(), "0" * 64)
    assert not (cache / "copy").exists()
    checksum = hashlib.sha256(b"official").hexdigest()
    assert data.asset(cache, "copy", source.as_uri(), checksum).read_bytes() == b"official"
    assert data.asset(cache, "copy", "invalid-url", checksum).read_bytes() == b"official"


def test_bad_geometry_and_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Not enough"):
        data.split_bounds(30)
    with pytest.raises(ValueError, match="token IDs"):
        data.write_arrays(np.array([0, -1]), tmp_path, 1, vocab=3)
    with pytest.raises(FileNotFoundError):
        data.parquet_files(tmp_path)
