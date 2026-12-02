"""Paired cold-start cache replay and block-resampled average precision for transfer episodes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from token_reuse.cache import simulate
from token_reuse.data import VOCAB, Array

Record = dict[str, Any]
Episode = tuple[Array, Array, Array, Array]


def replay(
    batch: Array,
    token: Array,
    scores: Array,
    warm_scores: Array,
    *,
    warmup: int = 99,
    capacity: int = 2048,
    width: int = 896,
) -> Record:
    """Replay one policy from an empty cache, updating its priority after each access.

    Args:
        batch: Consecutive batch IDs, repeated for each distinct token in each batch.
        token: Distinct token IDs in ascending order in each batch.
        scores: Priorities for the measured period or the entire trace.
        warm_scores: Priorities for the warmup period or the entire trace. Passing the
            same full vector twice runs the policy continuously across the measurement boundary.
        warmup: Initial batches excluded from counters. Warmup scores persist until refreshed.
        capacity: Number of persistent optimizer rows on the simulated device.
        width: Embedding width. Each row has two FP32 moments.

    Returns:
        All reference simulator counters, including hits, H2D bytes, D2H bytes and blocks.
    """
    if batch.ndim != 1 or not batch.size:
        raise ValueError("A replay needs a nonempty one-dimensional batch vector")
    split = int(np.searchsorted(batch, int(batch[0]) + warmup))
    warm = warm_scores[:split] if warm_scores.shape == batch.shape else warm_scores
    measured = scores[split:] if scores.shape == batch.shape else scores
    if warm.shape != (split,) or measured.shape != (len(batch) - split,):
        raise ValueError("Policy scores must align with their trace period")
    return simulate(
        batch,
        token,
        np.concatenate((warm, measured)),
        np.zeros(VOCAB, dtype=bool),
        capacity=capacity,
        width=width,
        warmup_batches=warmup,
    )


def _validate_predictions(y: Array, scores: Array) -> None:
    if y.ndim != 1 or scores.shape != y.shape or not np.isin(y, (0, 1)).all() or not np.isfinite(scores).all():
        raise ValueError("Predictions must be finite and aligned with one-dimensional binary labels")


def score_slices(y: Array, scores: Array, cumulative_counts: Array) -> Record:
    """Measure all requests and the fixed subgroup with 1–10 local occurrences through this batch."""
    _validate_predictions(y, scores)
    if cumulative_counts.shape != y.shape or not np.isfinite(cumulative_counts).all() or np.any(cumulative_counts < 1):
        raise ValueError("Each requested token needs a positive cumulative count including the current batch")
    masks = {"all": np.ones(len(y), dtype=bool), "rare_1_10": cumulative_counts <= 10}
    out: Record = {}
    for name, mask in masks.items():
        labels = y[mask]
        positives = int(labels.sum())
        out[name] = {
            "observations": len(labels),
            "positives": positives,
            "prevalence": positives / len(labels) if len(labels) else None,
            "average_precision": float(average_precision_score(labels, scores[mask])) if positives else None,
        }
    return out


def matched_concordance(
    batch: Array, y: Array, scores: Array, ref_counts: Array, local100: Array, total: Array
) -> Record:
    """Rank opposite-label observations with equal reference and local 100-batch counts.

    Compare post-warmup observations from a single episode with at most ten cumulative
    local occurrences. Match within the same 50-batch period, starting at batch 99.
    A tied score receives half credit. An observation can contribute to multiple pairs.
    """
    _validate_predictions(y, scores)
    if batch.shape != y.shape or batch.dtype.kind not in "iu" or np.any(batch < 0):
        raise ValueError("Provide nonnegative integer batch IDs aligned with scores")
    for counts in (ref_counts, local100, total):
        if counts.shape != y.shape or not np.isfinite(counts).all() or np.any(counts < 0):
            raise ValueError("Count features must be finite, nonnegative and aligned with scores")
        if np.any(np.floor(counts) != counts):
            raise ValueError("Match on exact integer occurrence or batch counts")
    if np.any((local100 < 1) | (local100 > total)):
        raise ValueError("Expected local counts including each current observation")
    selected = (batch >= 99) & (total <= 10)
    period = (batch[selected] - 99) // 50
    reference, local, selected_scores = ref_counts[selected], local100[selected], scores[selected]
    order = np.lexsort((selected_scores, local, reference, period))
    size = len(order)
    out: Record = {
        "concordance": None,
        "pairs": 0,
        "groups_with_pairs": 0,
        "observations_in_groups_with_pairs": 0,
        "tied_pairs": 0,
        "doubled_concordant_pairs": 0,
    }
    if not size:
        return out
    group_change = np.zeros(size - 1, dtype=bool)
    for key in (period, reference, local):
        sorted_key = key[order]
        group_change |= sorted_key[1:] != sorted_key[:-1]
    sorted_scores = selected_scores[order]
    group_start = np.r_[0, np.flatnonzero(group_change) + 1]
    tie_start = np.r_[0, np.flatnonzero(group_change | (sorted_scores[1:] != sorted_scores[:-1])) + 1]
    tie_end = np.r_[tie_start[1:], size]
    group_end = np.r_[group_start[1:], size]
    positive = np.r_[0, np.cumsum(y[selected][order], dtype=np.int64)]
    negative = np.arange(size + 1) - positive
    group_positive = positive[group_end] - positive[group_start]
    group_negative = negative[group_end] - negative[group_start]
    has_pairs = (group_positive > 0) & (group_negative > 0)
    pairs = int(group_positive @ group_negative)
    if not pairs:
        return out
    tie_group = np.searchsorted(group_start, tie_start, side="right") - 1
    tie_positive = positive[tie_end] - positive[tie_start]
    ties = int(tie_positive @ (negative[tie_end] - negative[tie_start]))
    wins = int(tie_positive @ (negative[tie_start] - negative[group_start[tie_group]]))
    return {
        "concordance": (2 * wins + ties) / (2 * pairs),
        "pairs": pairs,
        "groups_with_pairs": int(has_pairs.sum()),
        "observations_in_groups_with_pairs": int((group_end - group_start)[has_pairs].sum()),
        "tied_pairs": ties,
        "doubled_concordant_pairs": 2 * wins + ties,
    }


def _weighted_ap_lookup(y: Array, scores: Array, block: Array, draws: Array) -> Array:
    """Evaluate exact weighted AP once per distinct block multiplicity, respecting ties."""
    order = np.argsort(scores, kind="stable")[::-1]
    ordered_y = y[order]
    ordered_block = block[order]
    endpoints = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(y) - 1]
    unique, inverse = np.unique(draws, axis=0, return_inverse=True)
    result = np.full(len(unique), np.nan, dtype=np.float64)
    for i, multiplicities in enumerate(unique):
        weights = multiplicities[ordered_block]
        total = np.cumsum(weights)[endpoints]
        positive = np.cumsum(ordered_y * weights)[endpoints]
        if positive[-1]:
            gain = np.diff(positive, prepend=0)
            valid = gain > 0
            result[i] = (gain[valid] * (positive[valid] / total[valid])).sum() / positive[-1]
    return result[inverse]


def paired_block_ap(
    episodes: Sequence[Episode], *, block_batches: int = 100, repeats: int = 499, seed: int = 42
) -> Record:
    """Estimate a descriptive paired interval for the equally weighted mean episode AP gain.

    Args:
        episodes: Tuples of measured batch IDs, labels, baseline scores and candidate scores.
        block_batches: Minimum number of contiguous batches in a resampled block. The
            remainder is distributed over all blocks, to retain the complete episode.
        repeats: Number of paired stratified bootstrap replicates.
        seed: Independent, deterministic sampling across episodes.

    Returns:
        Candidate minus baseline macro AP, its empirical percentile interval conditional on
        the episodes, and the block layout. Overlapping future labels can cross block edges.
    """
    if not episodes or block_batches <= 0 or repeats < 2:
        raise ValueError("Provide episodes, a positive block width and at least two resamples")
    rng = np.random.default_rng(seed)
    resamples = np.zeros(repeats, dtype=np.float64)
    details: list[Record] = []
    for batch, y, baseline, candidate in episodes:
        _validate_predictions(y, baseline)
        _validate_predictions(y, candidate)
        if batch.shape != y.shape or batch.dtype.kind not in "iu" or not len(batch) or not np.any(y):
            raise ValueError("Each episode requires aligned integer batch IDs and at least one positive label")
        differences = np.diff(batch.astype(np.int64))
        if np.any((differences < 0) | (differences > 1)):
            raise ValueError("Batch IDs must be monotonically increasing without gaps")
        n_batches = int(batch[-1]) + 1 - int(batch[0])
        n_blocks = n_batches // block_batches
        if n_blocks < 2:
            raise ValueError("Each episode needs at least two complete blocks")
        widths = np.full(n_blocks, n_batches // n_blocks)
        widths[: n_batches % n_blocks] += 1
        boundaries = np.cumsum(widths)[:-1] + int(batch[0])
        block = np.searchsorted(boundaries, batch, side="right")
        draws = rng.multinomial(n_blocks, np.full(n_blocks, 1 / n_blocks), size=repeats)
        resamples += _weighted_ap_lookup(y, candidate, block, draws) - _weighted_ap_lookup(y, baseline, block, draws)
        delta = float(average_precision_score(y, candidate) - average_precision_score(y, baseline))
        details.append({"delta_ap": delta, "block_widths_batches": widths.tolist()})
    valid = np.isfinite(resamples)
    if valid.sum() < 2:
        raise ValueError("Fewer than two bootstrap replicates with defined AP for every episode")
    interval = np.quantile(resamples[valid] / len(details), [0.025, 0.975])
    return {
        "delta_macro_ap": float(np.mean([item["delta_ap"] for item in details])),
        "percentile_95": interval.tolist(),
        "episodes": details,
        "repeats": repeats,
        "valid_repeats": int(valid.sum()),
        "seed": seed,
        "min_block_width_batches": block_batches,
    }
