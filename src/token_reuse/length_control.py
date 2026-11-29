"""Generate pseudo-article boundaries from the training distribution of article lengths."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def shuffled_boundaries(
    boundaries: ArrayLike, train_end: int, token_count: int, *, seed: int = 42
) -> NDArray[np.int64]:
    """Place pseudo-documents from token zero using shuffled training article lengths.

    Args:
        boundaries: Strictly increasing observed article starts. Only differences
            between two observed starts in the training prefix supply lengths.
        train_end: Exclusive training end in tokens. A start at this offset is excluded.
        token_count: Length of the entire token stream, including evaluation periods.
        seed: Seed for the independent random permutation drawn in each cycle.

    Returns:
        Sorted interior token offsets. Each full cycle uses every training interval
        exactly once, including repeats of the same length. The final cycle may be partial.
    """
    if not 0 < train_end <= token_count <= np.iinfo(np.int64).max:
        raise ValueError("Expected 0 < train_end <= token_count within int64 offsets")
    starts = np.asarray(boundaries)
    if starts.ndim != 1 or starts.dtype.kind not in "iu":
        raise ValueError("Article starts must be a one-dimensional integer array")
    observed = starts[starts < train_end].astype(np.int64, copy=False)
    if len(observed) < 2 or observed[0] < 0 or np.any(observed[1:] <= observed[:-1]):
        raise ValueError("Need at least two strictly increasing nonnegative training article starts")
    lengths = np.diff(observed)
    rng = np.random.default_rng(seed)
    cuts: list[int] = []
    position = 0
    while True:
        for length in rng.permutation(lengths):
            position += int(length)
            if position >= token_count:
                return np.asarray(cuts, dtype=np.int64)
            cuts.append(position)
