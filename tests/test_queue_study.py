"""Check transfer of frozen first-shard statistics to an independent token stream."""

import numpy as np
import pytest

from token_reuse.article_gate import _prepare
from token_reuse.queue_study import transfer_prior


@pytest.mark.parametrize("max_id", [2, 7])
def test_transfer_handles_different_vocabularies_and_keeps_local_history(max_id: int) -> None:
    source_stream = np.array([1, 0, 4, 1, 2, 1, 3, 3])
    target_stream = np.array([max_id, 2, max_id, 1, 1, 1, 2, 2])
    boundaries = np.array([0, 1, 4])
    source = _prepare(source_stream, boundaries, 2, 2, {2}, 4)
    target = _prepare(target_stream, boundaries, 2, 2, {2}, 4)
    original = target.prior.copy()
    fresh = transfer_prior(source, target)
    overlap = min(len(source.prior), len(target.prior))
    np.testing.assert_array_equal(fresh.prior[:overlap], source.prior[:overlap])
    np.testing.assert_array_equal(fresh.common[:overlap], source.common[:overlap])
    assert not fresh.prior[overlap:].any() and not fresh.common[overlap:].any()
    np.testing.assert_array_equal(target.prior, original)
    assert fresh.snapshots is target.snapshots
    assert fresh.rows is target.rows
