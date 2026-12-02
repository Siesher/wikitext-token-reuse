"""Replay a fixed token-frequency prior on three disjoint pseudo-cold starts in WikiText-103."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from token_reuse.article_study import BATCH_SIZE, HORIZON, _features
from token_reuse.cache import simulate
from token_reuse.continuation import evaluation_rows
from token_reuse.data import VOCAB, Array
from token_reuse.dispersion import build_dispersion
from token_reuse.return_history_study import build_streams

ROOT = Path(__file__).resolve().parents[2]
BLEND_TRAIN_STARTS = (8_300, 9_000)
STARTS = (0, 5_000, 10_000)
PREDICTION_BATCHES = 400
PREFIX_BATCHES = 6_000
WARMUP = HORIZON - 1
CAPACITY = 2_048
WIDTH = 896
MODEL_DIGEST = "097ff3f9355b3fea645d3c232847aa3be16204370d88b9dc6ebe7ffe0fe7bcef"
Record = dict[str, Any]


def load_inputs(
    cache: Path, arrays: Path | None, model_path: Path
) -> tuple[dict[str, tuple[Array, Array]], CatBoostClassifier]:
    """Load both training streams and verify their tokens, article boundaries, and the frozen model."""
    reference = json.loads((ROOT / "reports/article-model-selection.json").read_text())
    if arrays is None:
        streams = build_streams(cache)
    else:
        streams = {
            name: (
                np.load(arrays / f"{name}-tokens.npy", mmap_mode="r", allow_pickle=False),
                np.load(arrays / f"{name}-headings.npy", mmap_mode="r", allow_pickle=False),
            )
            for name in ("primary", "transfer")
        }
    for name, pair in streams.items():
        for key, values in zip(("tokens_sha256", "headings_sha256"), pair, strict=True):
            if hashlib.sha256(memoryview(values)).hexdigest() != reference[key][name]:
                raise ValueError(f"{name} {key} mismatch")
    model = CatBoostClassifier()
    model.load_model(str(model_path))
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "model.json"
        model.save_model(str(path), format="json")
        payload = json.loads(path.read_bytes())
    payload.pop("model_info")  # Training timestamps can differ across independent reproductions.
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(canonical.encode()).hexdigest() != MODEL_DIGEST:
        raise ValueError("The article-model trees, feature map, or output transform differ from the frozen baseline")
    return streams, model


def estimate_prior(tokens: Array) -> Array:
    """Estimate the probability of at least one occurrence in a single early training batch."""
    if len(tokens) < PREFIX_BATCHES * BATCH_SIZE:
        raise ValueError("The reference stream has fewer than 6,000 complete batches")
    count = np.zeros(VOCAB, dtype=np.int64)
    for batch in tokens[: PREFIX_BATCHES * BATCH_SIZE].reshape(PREFIX_BATCHES, BATCH_SIZE):
        count[np.unique(batch)] += 1
    return count / PREFIX_BATCHES


def build_episode(
    tokens: Array,
    headings: Array,
    start: int,
    article: CatBoostClassifier,
    *,
    prediction_batches: int = PREDICTION_BATCHES,
) -> dict[str, Array]:
    """Build the frozen classifier's inputs from a new, empty local history."""
    left = start * BATCH_SIZE
    right = (start + prediction_batches + HORIZON) * BATCH_SIZE
    if start < 0 or prediction_batches <= WARMUP or right > len(tokens):
        raise ValueError("An episode needs a full warmup, a measured batch and all future labels")
    stream = tokens[left:right]
    observed = prediction_batches * BATCH_SIZE
    boundaries = headings[(headings >= left) & (headings < left + observed)] - left
    rows = evaluation_rows(stream, 0, prediction_batches)
    offsets, extra = build_dispersion(stream[:observed], boundaries)
    if rows["known_before"].any() or not np.array_equal(np.diff(offsets), np.bincount(rows["batch"])):
        raise ValueError("Each episode must start with an empty history and aligned feature rows")
    rows["batch_presence"] = extra[:, 0].astype(np.float64)
    rows["article_scores"] = article.predict_proba(_features(rows["x"], extra), thread_count=1)[:, 1]
    return rows


def blend_features(article_scores: Array, prior: Array) -> Array:
    """Form two bounded log-odds features in the same order during training and evaluation."""
    probabilities = np.clip(np.column_stack((article_scores, prior)), 1e-6, 1 - 1e-6)
    return np.log(probabilities / (1 - probabilities))


def fit_blend(
    tokens: Array, headings: Array, prior: Array, article: CatBoostClassifier
) -> tuple[LogisticRegression, Record]:
    """Fit the predeclared logistic model on post-training episodes of the first training shard alone."""
    features, labels = [], []
    for start in BLEND_TRAIN_STARTS:
        rows = build_episode(tokens, headings, start, article)
        chosen = rows["batch"] >= WARMUP
        features.append(blend_features(rows["article_scores"][chosen], prior[rows["token"][chosen]]))
        labels.append(rows["y"][chosen])
    y = np.concatenate(labels)
    model = LogisticRegression(C=1.0, solver="lbfgs", random_state=42, max_iter=500)
    model.fit(np.concatenate(features), y)
    if np.max(model.n_iter_) >= model.max_iter:
        raise RuntimeError("The fixed logistic model did not converge")
    return model, {
        "shard": "primary",
        "episode_starts": list(BLEND_TRAIN_STARTS),
        "local_fit_batches_half_open": [WARMUP, PREDICTION_BATCHES],
        "features": ["logit_article_catboost", "logit_reference_batch_presence"],
        "probability_clip": [1e-6, 1 - 1e-6],
        "C": 1.0,
        "solver": "lbfgs",
        "observations": len(y),
        "positives": int(y.sum()),
        "coefficients": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
    }


def run_episode(
    tokens: Array,
    headings: Array,
    start: int,
    prior: Array,
    article: CatBoostClassifier,
    blend: LogisticRegression,
    *,
    prediction_batches: int = PREDICTION_BATCHES,
) -> Record:
    """Replay the same trace with each policy, keeping identical initial host and cache contents."""
    rows = build_episode(tokens, headings, start, article, prediction_batches=prediction_batches)
    batch, token, y = rows["batch"], rows["token"], rows["y"]
    observed_batches = rows["batch_presence"]
    local_tokens = rows["x"][:, 3].astype(np.float64)
    frozen = prior[token]
    posterior = observed_batches + HORIZON * frozen
    model_scores = rows["article_scores"]
    blended_scores = blend.predict_proba(blend_features(model_scores, frozen))[:, 1]
    # At eviction time all residents share one denominator. Keeping the numerator
    # prevents an untouched resident's old score from retaining a smaller denominator.
    policies = {
        "local_occurrences": (local_tokens / (batch + 1), local_tokens),
        "local_batch_presence": (observed_batches / (batch + 1), observed_batches),
        "static_prior": (frozen, frozen),
        "prior_plus_local": (posterior / (HORIZON + batch + 1), posterior),
        "article_catboost": (model_scores, model_scores),
        "trained_article_prior": (blended_scores, blended_scores),
    }
    warm_end = int(np.searchsorted(batch, WARMUP))
    periods: Record = {}
    for period, stop, warmup in (("early", warm_end, 0), ("main", len(batch), WARMUP)):
        first = int(np.searchsorted(batch, warmup))
        labels = y[first:stop]
        metrics = {}
        for name, (ranking, priority) in policies.items():
            capacities = (CAPACITY,) if period == "early" else (CAPACITY, 1843)
            cache_metrics = {}
            for capacity in capacities:
                replay = simulate(
                    batch[:stop],
                    token[:stop],
                    priority[:stop],
                    rows["known_before"],
                    capacity=capacity,
                    width=WIDTH,
                    warmup_batches=warmup,
                )
                if replay["requests"] != len(labels):
                    raise ValueError("AP and traffic use different requests")
                cache_metrics[str(capacity)] = {
                    k: replay[k] for k in ("hit_rate", "misses", "h2d_bytes", "d2h_bytes", "traffic_bytes")
                }
            metrics[name] = {
                "average_precision": float(average_precision_score(labels, ranking[first:stop])),
                "cache": cache_metrics,
            }
        periods[period] = {
            "local_batches_half_open": [warmup, int(batch[stop - 1]) + 1],
            "requests": len(labels),
            "positives": int(labels.sum()),
            "policies": metrics,
        }
    return {"start_batch": start, "stop_including_label_tail": start + prediction_batches + HORIZON, "periods": periods}


def main() -> None:
    """Evaluate the predeclared cold episodes with no access to the official test shard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument(
        "--arrays", type=Path, help="Optional directory of token and heading NPY files with published hashes."
    )
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/article-selection/selected.cbm")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("cold_start.json"))
    args = parser.parse_args()
    streams, article = load_inputs(args.cache, args.arrays, args.model)
    prior = estimate_prior(streams["primary"][0])
    blend, blend_recipe = fit_blend(*streams["primary"], prior, article)
    result = {
        "source": "WikiText-103 train, verified against reports/article-model-selection.json",
        "model_semantic_sha256": MODEL_DIGEST,
        "batch_tokens": BATCH_SIZE,
        "horizon_batches": HORIZON,
        "reference": {"shard": "primary", "batches_half_open": [0, PREFIX_BATCHES], "labels_used": False},
        "trained_article_prior": blend_recipe,
        "episodes_shard": "transfer",
        "cache": {
            "primary_capacity_rows": CAPACITY,
            "secondary_capacity_rows": 1843,
            "row_bytes": 2 * WIDTH * 4,
            "initial_residents": 0,
            "initial_host_rows": 0,
        },
        "protocol": [
            "Each episode starts a new stream. No local features or cache contents carry across starts.",
            "The last 100 batches of each 500-batch excerpt supply labels only.",
            "The static prior is known per-token presence frequency across the reference prefix, zero for unseen tokens.",
            "The hybrid adds exactly 100 times the static prior to the local count of batches containing the token.",
            "Frequency-based scores rank tokens, without calibration to the 100-batch return probability.",
            "Main traffic continues the same cache after 99 warm-up batches; early traffic describes the warm-up itself.",
            "Each row holds two FP32 states of width 896. Transfer counts refer to payload, excluding metadata and final flush.",
            "Article CatBoost uses the previously selected classifier trained on primary batches [99,8141).",
        ],
        "episodes": [run_episode(*streams["transfer"], start, prior, article, blend) for start in STARTS],
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    logging.basicConfig(level=logging.INFO)
    logging.info("Wrote three pseudo-cold episodes to %s", args.output)


if __name__ == "__main__":
    main()
