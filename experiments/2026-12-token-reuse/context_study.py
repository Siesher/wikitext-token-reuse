"""Evaluate frozen return priors and supervised text-context contrasts on sealed WikiText intervals."""

from __future__ import annotations

import argparse
import json
import logging
import platform
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import catboost
import numpy as np
import sklearn
from catboost import CatBoostClassifier
from cold_start import PREFIX_BATCHES, blend_features, estimate_prior
from context_data import (
    MEASURED,
    OBSERVED,
    ROOT,
    TOTAL,
    WARMUP,
    Episode,
    load_reference,
    make_rows,
    train_episodes,
    transfer_episodes,
)
from context_features import CONDITIONAL_NAMES, TOPIC_NAMES, ContextReference, fit_reference, transform_context
from context_metrics import matched_concordance, paired_block_ap, replay, score_slices
from scipy.special import expit
from threadpoolctl import threadpool_limits

from token_reuse.article_study import BATCH_SIZE, HORIZON
from token_reuse.data import FEATURES, VOCAB, Array, file_sha
from token_reuse.dispersion import COLUMN_NAMES

LOG = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
Record = dict[str, Any]
NAMES = (*FEATURES, *COLUMN_NAMES, "reference_batch_presence", *CONDITIONAL_NAMES, *TOPIC_NAMES)
MODELS = {"history_prior": 15, "return_prior_model": 17, "text_context_model": 19}
PARAMS = dict(
    iterations=180,
    depth=6,
    learning_rate=0.1,
    l2_leaf_reg=5,
    loss_function="Logloss",
    thread_count=6,
    random_seed=42,
    verbose=False,
    allow_writing_files=False,
)
PAIRS = [
    ("static_prior", "history_prior"),
    ("previous_blend", "history_prior"),
    ("history_prior", "return_prior_model"),
    ("return_prior_model", "text_context_model"),
    ("static_prior", "text_context_model"),
]


def inputs(episode: Episode, ref: ContextReference, prior: Array) -> tuple[dict[str, Array], Array, float]:
    """Prepare aligned, causal model inputs; report incremental offline context extraction time."""
    rows = make_rows(episode)
    observed = episode.tokens[: OBSERVED * BATCH_SIZE].reshape(OBSERVED, BATCH_SIZE)
    start = perf_counter()
    extra = transform_context(ref, observed, rows["batch"], rows["token"])
    elapsed = perf_counter() - start
    x = np.asfortranarray(np.column_stack((rows["article_x"], prior[rows["token"]], extra)), dtype=np.float32)
    return rows, x, elapsed


def train(
    tokens: Array, headings: Array, ref: ContextReference, prior: Array
) -> tuple[dict[str, CatBoostClassifier], Record]:
    """Fit nested feature ablations with a single recipe on the exact same observations."""
    parts, labels, metadata = [], [], []
    for episode in train_episodes(tokens, headings):
        rows, x, _ = inputs(episode, ref, prior)
        selection = rows["batch"] >= WARMUP
        parts.append(x[selection])
        labels.append(rows["y"][selection])
        metadata.append({"name": episode.name, **episode.meta, "observations": int(selection.sum())})
    x_train = np.asfortranarray(np.concatenate(parts))
    y_train = np.concatenate(labels)
    del parts, labels
    models, times = {}, {}
    for name, n_cols in MODELS.items():
        LOG.info("Fitting %s on %d observations", name, len(y_train))
        model = CatBoostClassifier(**PARAMS)
        start = perf_counter()
        model.fit(x_train[:, :n_cols], y_train)
        times[name] = perf_counter() - start
        models[name] = model
    return models, {
        "episodes": metadata,
        "observations": len(y_train),
        "positives": int(y_train.sum()),
        "fit_seconds": times,
    }


def batch_scores(model: CatBoostClassifier, x: Array, offsets: Array) -> tuple[Array, Record]:
    """Time single-thread CPU calls on individual batches with already-prepared features."""
    pieces, sample_ms = [], []
    for idx, (left, right) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        start = perf_counter()
        pieces.append(model.predict_proba(x[left:right], thread_count=1)[:, 1])
        if idx >= WARMUP:
            sample_ms.append((perf_counter() - start) * 1000)
    return np.concatenate(pieces), {
        "median_ms_per_batch": median(sample_ms),
        "p95_ms_per_batch": float(np.quantile(sample_ms, 0.95)),
    }


def evaluate(
    episode: Episode,
    ref: ContextReference,
    prior: Array,
    models: dict[str, CatBoostClassifier],
    previous: CatBoostClassifier,
    mix: Record,
) -> tuple[Record, dict[str, Array]]:
    """Compare all rankings and retention policies on the identical chronological trace."""
    rows, x, feature_seconds = inputs(episode, ref, prior)
    batch, token, y = rows["batch"], rows["token"], rows["y"]
    offsets = np.r_[0, np.flatnonzero(np.diff(batch)) + 1, len(batch)]
    measured = slice(int(offsets[WARMUP]), None)
    static = prior[token]
    local = rows["x"][:, 3].astype(np.float64)
    posterior = x[:, 6].astype(np.float64) + HORIZON * static
    frozen = previous.predict_proba(x[:, :14], thread_count=1)[:, 1]
    scores = {
        "local_frequency": local / (batch + 1),
        "static_prior": static,
        "prior_plus_local": posterior / (batch + 1 + HORIZON),
        "previous_blend": expit(blend_features(frozen, static) @ mix["coefficients"] + mix["intercept"]),
        "conditional_lookup": x[:, 15],
    }
    timings = {}
    for name, n_cols in MODELS.items():
        scores[name], timings[name] = batch_scores(models[name], x[:, :n_cols], offsets)
    ref_counts = np.rint(static[measured] * PREFIX_BATCHES).astype(np.int32)
    metrics = {}
    for name, values in scores.items():
        m = values[measured]
        ranking = score_slices(y[measured], m, local[measured])
        matched = matched_concordance(batch[measured], y[measured], m, ref_counts, x[measured, 2], local[measured])
        policy = {"prior_plus_local": posterior, "local_frequency": local}.get(name, values)
        traffic = {}
        for capacity in (2048, 1843):
            outcome = replay(batch, token, policy, policy, warmup=WARMUP, capacity=capacity, width=896)
            if outcome["requests"] != len(m):
                raise RuntimeError("Cache replay must measure the exact same population as AP")
            traffic[str(capacity)] = {k: v for k, v in outcome.items() if k != "blocks"}
        metrics[name] = {"ap": ranking, "matched": matched, "cache": traffic}
    return (
        {
            "name": episode.name,
            **episode.meta,
            "metrics": metrics,
            "cpu_scoring": timings,
            "extra_context_ms_per_batch_offline": 1000 * feature_seconds / OBSERVED,
        },
        {"batch": batch[measured], "y": y[measured], **{name: value[measured] for name, value in scores.items()}},
    )


def run(cache: Path, arrays: Path | None) -> Record:
    """Execute a fixed protocol, keeping all labels external to reference feature generation at transfer."""
    tokens, headings = load_reference(cache, arrays)
    reference = tokens[: PREFIX_BATCHES * BATCH_SIZE].reshape(PREFIX_BATCHES, BATCH_SIZE)
    start = perf_counter()
    ref = fit_reference(reference, VOCAB, HORIZON)
    reference_seconds = perf_counter() - start
    prior = estimate_prior(tokens)
    models, training = train(tokens, headings, ref, prior)
    previous = CatBoostClassifier()
    model_path = ROOT / "artifacts/article-selection/selected.cbm"
    previous.load_model(str(model_path))
    mix_path = HERE / "cold_start.json"
    mix = json.loads(mix_path.read_text())["trained_article_prior"]
    episodes, predictions = [], []
    for episode in transfer_episodes(cache):
        LOG.info("Evaluating %s", episode.name)
        metrics, pred = evaluate(episode, ref, prior, models, previous, mix)
        episodes.append(metrics)
        predictions.append(pred)
    comparisons = {}
    for a, b in PAIRS:
        comparisons[f"{b}_minus_{a}"] = paired_block_ap([(p["batch"], p["y"], p[a], p[b]) for p in predictions])
    return {
        "protocol": {
            "target": "present in any of batches t+1 ... t+100",
            "reference_batches": [0, PREFIX_BATCHES],
            "reference_supervised_anchor_batches": [0, PREFIX_BATCHES - HORIZON],
            "batch_tokens": BATCH_SIZE,
            "warmup": WARMUP,
            "measured": MEASURED,
            "total": TOTAL,
            "primary_metric": "unweighted mean of episode average precision (AP)",
            "model_features": {k: NAMES[:limit] for k, limit in MODELS.items()},
            "catboost": PARAMS,
            "old_model_file_sha256": file_sha(model_path),
            "old_blend_file_sha256": file_sha(mix_path),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "catboost": catboost.__version__,
        },
        "reference": {
            "elapsed_seconds": reference_seconds,
            "additional_cpu_table_bytes": sum(a.nbytes for a in (ref.embedding, ref.conditional, ref.direction)),
            "static_prior_bytes": prior.nbytes,
        },
        "training": training,
        "episodes": episodes,
        "paired_macro_ap": comparisons,
    }


def main() -> None:
    """Run from verified local assets and write the complete evaluation as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument("--arrays", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "context_study.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=1):
        result = run(args.cache, args.arrays)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    LOG.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
