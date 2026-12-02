"""Regression checks for the causal context and paired evaluation in the defense study."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

STUDY = Path(__file__).resolve().parents[1] / "experiments" / "2026-12-token-reuse"


def test_conditional_prior_uses_only_complete_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(STUDY))
    features = import_module("context_features")
    rng = np.random.default_rng(42)
    n, vocab, horizon = 72, 30, 5
    batches = rng.integers(0, vocab - 2, size=(n, 10))
    batches[-2, :] = vocab - 2  # Present once, but its label never matures.
    ref = features.fit_reference(batches, vocab, horizon)
    present = [set(row) for row in batches]
    future = [set.union(*present[t + 1 : t + horizon + 1]) for t in range(n - horizon)]
    support = np.array([sum(k in row for row in present[: n - horizon]) for k in range(vocab)])
    positives = np.array([sum(k in present[t] and k in later for t, later in enumerate(future)) for k in range(vocab)])
    groups = np.array([int(np.log2(max(1, sum(k in row for row in present)))) for k in range(vocab)])
    prior = (sum(positives) + 0.5) / (sum(support) + 1)
    for k in range(vocab):
        peers = groups == groups[k]
        group_rate = (sum(positives[peers]) + prior) / (sum(support[peers]) + 1)
        expected = (positives[k] + 32 * group_rate) / (support[k] + 32)
        np.testing.assert_allclose(ref.conditional[k], [expected, np.log1p(support[k])], rtol=1e-6)


def test_topic_scores_exclude_candidate_and_ignore_future(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(STUDY))
    features = import_module("context_features")
    rng = np.random.default_rng(42)
    ref = features.fit_reference(rng.integers(0, 40, size=(90, 12)), 40, horizon=3)
    batches = rng.integers(0, 40, size=(11, 12))
    times = np.array([7, 0, 7, 4])
    ids = batches[times, 3]
    scores = features.transform_context(ref, batches, times, ids)
    assert np.abs(scores[:, 2:]).max() > 0.001
    for i, (t, k) in enumerate(zip(times, ids, strict=True)):
        for col, steps in [(2, range(t, t + 1)), (3, range(max(0, t - 4), t))]:
            context = np.zeros(ref.embedding.shape[1], dtype=np.float32)
            for step in steps:
                context += ref.embedding[sorted(set(batches[step]) - {k})].sum(axis=0)
            score = context @ ref.direction[k] / max(np.linalg.norm(context), np.finfo(np.float32).eps)
            assert scores[i, col] == pytest.approx(score, abs=1e-5)
        # A future batch outside the vocabulary immediately exposes an accidental read.
        altered = batches.copy()
        altered[t + 1 :] = 9999
        single = features.transform_context(ref, altered, times[i : i + 1], ids[i : i + 1])
        np.testing.assert_array_equal(single[0], scores[i])


def test_opposite_label_pairs_respect_frequency_and_time_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(STUDY))
    metrics = import_module("context_metrics")
    batch = np.array([98, 99, 100, 101, 105, 148, 149, 149, 150])
    y = np.array([0, 1, 0, 0, 1, 0, 0, 1, 1])
    scores = np.array([0, 2, 1, 2, 0, 8, 1, 0, 5])
    reference = np.array([4, 4, 4, 4, 4, 14, 4, 4, 4])
    local = np.array([1, 1, 1, 1, 1, 1, 1, 1, 2])
    total = np.array([1, 3, 10, 4, 2, 2, 2, 11, 2])
    got = metrics.matched_concordance(batch, y, scores, reference, local, total)
    # Eligible group scores: positives 2 and 0, negatives 1 and 2. One win, one tie.
    assert got["concordance"] == 0.375
    assert (got["pairs"], got["tied_pairs"], got["groups_with_pairs"], got["observations_in_groups_with_pairs"]) == (
        4,
        1,
        1,
        4,
    )


def test_block_interval_matches_replicated_paired_ap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(STUDY))
    metrics = import_module("context_metrics")
    batch = np.arange(99, 107)
    y = np.array([1, 0, 1, 0, 0, 1, 0, 1])
    baseline = np.array([1, 1, 3, 4, 5, 5, 3, 2])
    candidate = np.array([1, 0, 1, 0, 1, 1, 0, 1])
    output = metrics.paired_block_ap([(batch, y, baseline, candidate)], block_batches=4, repeats=20)
    draws = np.random.default_rng(42).multinomial(2, [0.5, 0.5], size=20)
    deltas = []
    for multiplicities in draws:
        rows = np.repeat(np.arange(len(y)), np.repeat(multiplicities, 4))
        deltas.append(
            average_precision_score(y[rows], candidate[rows]) - average_precision_score(y[rows], baseline[rows])
        )
    np.testing.assert_allclose(output["percentile_95"], np.quantile(deltas, [0.025, 0.975]))
    assert output["delta_macro_ap"] == pytest.approx(
        average_precision_score(y, candidate) - average_precision_score(y, baseline)
    )
