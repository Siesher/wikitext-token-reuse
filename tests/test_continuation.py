"""Confirm chronological continuation features, labels and initial cache inventory."""

from pathlib import Path

import numpy as np
import pytest

from token_reuse import data
from token_reuse.continuation import evaluation_rows


@pytest.mark.parametrize("horizon", [7, 100])
def test_matches_original_arrays_with_full_prefix(tmp_path: Path, horizon: int) -> None:
    rng = np.random.default_rng(42)
    blocks = rng.integers(0, 8, size=(650, 6), dtype=np.int32)
    start, stop = data.split_bounds(len(blocks), horizon)["valid"]
    blocks[start, :2] = 9
    blocks[start + horizon, 3] = 9
    blocks[stop - 1, 0] = 10
    blocks[0, 0] = 11
    stream = np.r_[blocks.ravel(), 9]
    data.write_arrays(stream, tmp_path, batch_size=6, horizon=horizon, vocab=12)
    result = evaluation_rows(stream, start, stop, batch_size=6, horizon=horizon)
    for key in ("x", "y", "batch", "token"):
        expected = np.load(tmp_path / f"valid_{key}.npy", allow_pickle=False)
        assert result[key].dtype == expected.dtype
        np.testing.assert_array_equal(result[key], expected)
    assert result["known_before"].shape == (data.VOCAB,)
    assert result["known_before"].dtype == np.bool_
    np.testing.assert_array_equal(result["known_before"][:12], np.load(tmp_path / "known_before.npy"))
    assert not np.any(result["known_before"][12:])
    assert result["y"][(result["batch"] == start) & (result["token"] == 9)].item() == 1
    assert result["y"][(result["batch"] == stop - 1) & (result["token"] == 10)].item() == 0


def test_first_batch_has_empty_inventory_and_uncensored_future() -> None:
    stream = np.array([1, 1, 2, 2, 1, 3], dtype=np.uint32)
    result = evaluation_rows(stream, 0, 1, batch_size=2, horizon=2)
    np.testing.assert_array_equal(result["x"], [[2, 2, 2, 2, np.nan, np.nan]])
    assert not result["known_before"].any()
    assert result["y"].item() == 1
    with pytest.raises(ValueError, match="complete future horizon"):
        evaluation_rows(stream, 0, 2, batch_size=2, horizon=2)
