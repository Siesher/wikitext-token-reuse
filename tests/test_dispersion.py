"""Verify causal batch and document dispersion in the exact observation order."""

from __future__ import annotations

import numpy as np
import pytest

from token_reuse.dispersion import COLUMN_NAMES, build_dispersion


def test_hand_calculated_document_spans_and_intervening_batches() -> None:
    ids = [8, 8, 1, 1, 8, 3, 3, 2, 2, 1, 7, 1, 6]
    offsets, features = build_dispersion(ids, [0, 2, 4, 6, 7, 11], batch_size=4)
    assert offsets.dtype == np.int64
    assert features.dtype == np.float32
    np.testing.assert_array_equal(offsets, [0, 2, 5, 8])
    np.testing.assert_allclose(
        features,
        [
            [1, 1, 0, 0.25, 2, 2, -1, 0],  # Batch 0, IDs 1 and 8
            [1, 1, 1, 0.75, 0, 2, 0, 2],
            [1, 1, 0, 0.1, 1, 1, -1, 0],  # Batch 1, IDs 2, 3 and 8
            [1, 1, 2, 0.5, 0, 1, 0, 1],
            [2, 2, 2, 0.5, 0, 1, 1, 2],
            [2, 3, 2, 2.5 / 6, 1, 1, 0, 2],  # Batch 2, IDs 1, 2 and 7
            [2, 2, 1, 0.25, 0, 1, 0, 2],
            [1, 1, 1, 0.25, 0, 1, 0, 1],
        ],
    )


def test_future_articles_do_not_change_features_and_batch_edge_is_causal() -> None:
    ids = [99, 4, 99, 99, 4, 9, 4, 5, 17]
    starts = [4, 7, 8]
    offsets, features = build_dispersion(ids, starts, batch_size=4)
    # The next document starts exactly at the boundary, unseen at the end of batch 0.
    np.testing.assert_array_equal(features[:2, 2], 0)
    np.testing.assert_array_equal(features[:2, 4], [1, 3])
    for cut in (4, 8):
        short_offsets, short_features = build_dispersion(
            ids[:cut], [0, *(start for start in starts if start <= cut)], batch_size=4
        )
        np.testing.assert_array_equal(short_offsets, offsets[: len(short_offsets)])
        np.testing.assert_array_equal(short_features, features[: short_offsets[-1]])
    alternative_ids = ids[:4] + [0] * 8
    _, alternative = build_dispersion(alternative_ids, [1 + len(ids)], batch_size=4)
    np.testing.assert_array_equal(features[:2], alternative[:2])


@pytest.mark.parametrize(("ids", "boundaries"), [([], []), ([], [0]), ([17, 4], [1, 2])])
def test_empty_and_partial_batches(ids: list[int], boundaries: list[int]) -> None:
    offsets, features = build_dispersion(ids, boundaries, batch_size=4)
    np.testing.assert_array_equal(offsets, [0])
    assert features.shape == (0, len(COLUMN_NAMES))


@pytest.mark.parametrize(
    ("ids", "starts", "size"),
    [([1, 1], [0, 0], 1), ([1, 1], [3], 1), ([1, 1], [-1], 1), ([-1], [], 1), ([1.5], [], 1), ([1], [], 0)],
)
def test_invalid_inputs_are_rejected(ids: list[float], starts: list[int], size: int) -> None:
    with pytest.raises(ValueError):
        build_dispersion(ids, starts, batch_size=size)
