"""Check prefix isolation and length preservation in the randomized boundary control."""

import numpy as np
import pytest

from token_reuse.length_control import shuffled_boundaries


def test_full_cycles_preserve_empirical_lengths_and_repeated_counts() -> None:
    # Completed training intervals have lengths 2, 2 and 6. The leading 1-token
    # fragment and the segment ending at the training cutoff are excluded.
    cuts = shuffled_boundaries([1, 3, 5, 11, 15, 29], train_end=15, token_count=41)
    cycles = np.diff(np.r_[0, cuts]).reshape(4, 3)
    np.testing.assert_array_equal(np.sort(cycles, axis=1), np.tile([2, 2, 6], (4, 1)))
    assert cuts.dtype == np.int64
    assert cuts[-1] == 40


def test_seed_reproduces_boundaries_independently_of_future_articles() -> None:
    prefix = [3, 5, 8, 13, 20]
    baseline = shuffled_boundaries(prefix, 25, 97)
    assert np.array_equal(shuffled_boundaries([*prefix, 25, 57, 73], 25, 97, seed=42), baseline)
    assert not np.array_equal(shuffled_boundaries(prefix, 25, 97, seed=43), baseline)


def test_terminal_cut_is_omitted_and_insufficient_history_is_rejected() -> None:
    assert shuffled_boundaries([4, 7], 8, 12).tolist() == [3, 6, 9]
    with pytest.raises(ValueError, match="two strictly increasing"):
        shuffled_boundaries([4, 8, 11], 8, 12)
    with pytest.raises(ValueError, match="two strictly increasing"):
        shuffled_boundaries([2, 2], 8, 12)
