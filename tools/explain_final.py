"""Explain two frozen CatBoost classifiers on the primary chronological validation split.

Run after the data, cat6 and article-selection training commands documented in the README:
    uv run --locked --extra notebook python tools/explain_final.py
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from catboost import CatBoostClassifier, Pool
from lime.lime_tabular import LimeTabularExplainer
from sklearn.metrics import average_precision_score, r2_score
from tokenizers import Tokenizer

from token_reuse.article_study import BATCH_SIZE, _features
from token_reuse.data import (
    FEATURES,
    PARQUET_SHA,
    PARQUET_URL,
    STREAM_SHA,
    TOKENIZER_SHA,
    TOKENIZER_URL,
    Array,
    asset,
    file_sha,
    read_rows,
    split_bounds,
)
from token_reuse.dispersion import COLUMN_NAMES, build_dispersion
from token_reuse.documents import encode_document_rows
from token_reuse.models import Partition
from token_reuse.queue_study import _write_json

SEED = 42
NAMES = (*FEATURES, *COLUMN_NAMES)
BACKGROUND = 65_536
LOCAL = 8_192
LIME_CHECK = 2_048
GLOBAL = 2_048
MODEL_FEATURES = {"article": NAMES, "cat6": FEATURES}
Record = dict[str, Any]


def lime_explanation(model: CatBoostClassifier, background: Array, query: Array, names: tuple[str, ...]) -> Record:
    """Explain one probability using the official tabular LIME quartile discretizer.

    LIME fits its weighted surrogate on synthetic neighbors. An independent draw
    from the same fitted marginal-bin distribution measures out-of-sample fidelity.
    CatBoost receives its original missing values for negative imputed gap features.
    """
    background = np.nan_to_num(background, nan=-1.0).astype(np.float64)
    query = np.nan_to_num(query, nan=-1.0).astype(np.float64)
    explainer = LimeTabularExplainer(
        background,
        feature_names=list(names),
        class_names=["absent", "return"],
        mode="classification",
        discretizer="quartile",
        discretize_continuous=True,
        feature_selection="none",
        random_state=SEED,
    )

    def probabilities(samples: Array) -> Array:
        """Restore the two absence sentinels before calling the frozen black box."""
        raw = samples.copy()
        raw[:, 4:6] = np.where(raw[:, 4:6] < 0, np.nan, raw[:, 4:6])
        return np.asarray(model.predict_proba(raw, thread_count=2))

    local = explainer.explain_instance(
        query,
        probabilities,
        labels=(1,),
        num_features=len(names),
        num_samples=LOCAL,
        distance_metric="euclidean",
    )
    coefficients = np.zeros(len(names))
    bins = {}
    for (index, weight), (description, _) in zip(local.local_exp[1], local.as_list(label=1), strict=True):
        coefficients[index] = weight
        bins[names[index]] = description
    # In this interpretable representation every feature agrees with the anchor's own bin.
    anchor = float(local.intercept[1] + coefficients.sum())
    if not np.isclose(anchor, np.asarray(local.local_pred).item(), atol=1e-10):
        raise AssertionError("LIME coefficients fail to reconstruct its anchor prediction")

    rng = np.random.default_rng(SEED + 1)
    discretizer = explainer.discretizer
    train_bins = discretizer.discretize(background)
    independent = np.column_stack([rng.choice(train_bins[:, j], size=LIME_CHECK) for j in range(len(names))])
    # The public inverse uses the same fitted, bin-truncated normal distributions as LIME.
    synthetic = discretizer.undiscretize(independent.copy())
    agreement = (independent == discretizer.discretize(query)).astype(float)
    distances = np.sqrt(np.sum((1.0 - agreement) ** 2, axis=1))
    weights = explainer.base.kernel_fn(distances)
    truth = probabilities(synthetic)[:, 1]
    predictions = local.intercept[1] + agreement @ coefficients
    invalid_counts = (
        (synthetic[:, 0] > synthetic[:, 1]) | (synthetic[:, 1] > synthetic[:, 2]) | (synthetic[:, 2] > synthetic[:, 3])
    )
    return {
        "reference_probability": float(local.intercept[1]),
        "local_probability": anchor,
        "contributions": dict(zip(names, coefficients.tolist(), strict=True)),
        "conditions": bins,
        "fit_weighted_r2": float(local.score),
        "validation_weighted_r2": float(r2_score(truth, predictions, sample_weight=weights)),
        "validation_weighted_rmse": float(np.sqrt(np.average((truth - predictions) ** 2, weights=weights))),
        "check_fraction_violating_nested_counts": float(invalid_counts.mean()),
    }


def shap_explanations(model: CatBoostClassifier, rows: Array) -> tuple[Array, Array, float]:
    """Compute native TreeSHAP in raw log-odds and validate local additivity for every supplied row."""
    contributions = model.get_feature_importance(Pool(rows), type="ShapValues", thread_count=2)
    raw_prediction = np.asarray(model.predict(rows, prediction_type="RawFormulaVal", thread_count=2))
    error = float(np.max(np.abs(contributions.sum(axis=1) - raw_prediction)))
    if error > 1e-8:
        raise AssertionError("TreeSHAP failed to reconstruct raw predictions")
    return contributions[:, :-1], contributions[:, -1], error


def group_metrics(labels: Array, scores: Array) -> Record:
    """Measure ranking and thresholded error counts inside one validation group."""
    prediction = scores >= 0.5
    positive = labels == 1
    return {
        "n": int(len(labels)),
        "positives": int(positive.sum()),
        "ap": float(average_precision_score(labels, scores)) if positive.any() else None,
        "false_positives": int(np.count_nonzero(prediction & ~positive)),
        "false_negatives": int(np.count_nonzero(~prediction & positive)),
    }


def run(cache: Path, artifacts: Path) -> Record:
    """Construct causal article features, score frozen models and explain identical paired validation cases."""
    parquet = asset(cache, "train.parquet", PARQUET_URL, PARQUET_SHA)
    tokenizer = asset(cache, "qwen2-tokenizer.json", TOKENIZER_URL, TOKENIZER_SHA)
    text, _ = read_rows([parquet], 100_000)
    stream, headings = encode_document_rows(text, tokenizer)
    if hashlib.sha256(memoryview(stream)).hexdigest() != STREAM_SHA:
        raise ValueError("The token sequence does not match the published coursework corpus")
    bounds = split_bounds(len(stream) // BATCH_SIZE)
    cut = bounds["valid"][1] * BATCH_SIZE
    offsets, article = build_dispersion(stream[:cut], headings[headings < cut])
    matrices: dict[str, Array] = {}
    train, valid = (Partition.load(artifacts / "data", split) for split in ("train", "valid"))
    for split, rows in (("train", train), ("valid", valid)):
        start, stop = bounds[split]
        support = article[offsets[start] : offsets[stop]]
        if not np.array_equal(np.bincount(rows.batch, minlength=stop)[start:stop], np.diff(offsets[start : stop + 1])):
            raise ValueError("Article and baseline rows have different batch sizes")
        matrices[split] = _features(rows.x, support)
    del article
    sampled = np.sort(np.random.default_rng(SEED).choice(len(valid.y), size=GLOBAL, replace=False))
    train_sample = np.sort(np.random.default_rng(SEED).choice(len(train.y), size=BACKGROUND, replace=False))
    models = {}
    scores, hashes = {}, {}
    for key, path in (
        ("article", artifacts / "article-selection" / "selected.cbm"),
        ("cat6", artifacts / "models" / "cat6.cbm"),
    ):
        model = CatBoostClassifier()
        model.load_model(str(path))
        models[key] = model
        hashes[key] = file_sha(path)
        scores[key] = model.predict_proba(matrices["valid"][:, : len(MODEL_FEATURES[key])], thread_count=2)[:, 1]
    cases: list[Record] = []
    rng = np.random.default_rng(SEED)
    decoder = Tokenizer.from_file(str(tokenizer))
    for kind, predicate in (
        ("FP", (scores["article"] >= 0.5) & (valid.y == 0)),
        ("FN", (scores["article"] < 0.5) & (valid.y == 1)),
    ):
        index = int(rng.choice(np.flatnonzero(predicate)))
        features = matrices["valid"][index]
        batch, token = int(valid.batch[index]), int(valid.token[index])
        full = len(stream) // BATCH_SIZE * BATCH_SIZE
        future = np.flatnonzero(stream[(batch + 1) * BATCH_SIZE : full] == token)
        next_gap = int(future[0] // BATCH_SIZE) + 1 if len(future) else None
        if bool(next_gap is not None and next_gap <= 100) != bool(valid.y[index]):
            raise ValueError("The traced subsequent occurrence disagrees with the stored label")
        cases.append(
            {
                "kind": kind,
                "row": index,
                "batch": batch,
                "token": token,
                "token_text": decoder.decode([token], skip_special_tokens=False),
                "observed_next_gap_batches": next_gap,
                "target": int(valid.y[index]),
                "inputs": {
                    name: float(value) if np.isfinite(value) else None
                    for name, value in zip(NAMES, features, strict=True)
                },
                "models": {},
            }
        )
    indices = [case["row"] for case in cases]
    global_shap, shap_checks = {}, {}
    for key, names in MODEL_FEATURES.items():
        x = matrices["valid"][:, : len(names)]
        background = matrices["train"][train_sample, : len(names)]
        values, bases, max_error = shap_explanations(models[key], x[np.r_[sampled, indices]])
        global_shap[key] = dict(zip(names, np.mean(abs(values[:GLOBAL]), axis=0).tolist(), strict=True))
        shap_checks[key] = max_error
        for k, case in enumerate(cases):
            lime = lime_explanation(models[key], background, x[indices[k]], names)
            probability = float(scores[key][case["row"]])
            case["models"][key] = {
                "probability": probability,
                "shap": {
                    "base_log_odds": float(bases[GLOBAL + k]),
                    "contributions": dict(zip(names, values[GLOBAL + k].tolist(), strict=True)),
                },
                "lime": {**lime, "anchor_absolute_error": abs(lime["local_probability"] - probability)},
            }
    lifetime = valid.x[:, FEATURES.index("count_total")]
    groups = {
        group: {key: group_metrics(valid.y[mask], prob[mask]) for key, prob in scores.items()}
        for group, mask in (
            ("all", lifetime > 0),
            ("1-10", lifetime <= 10),
            ("11-100", (lifetime > 10) & (lifetime <= 100)),
            ("101+", lifetime > 100),
        )
    }
    return {
        "source": "First 100000 nonempty training rows; previously examined late primary validation; no official test rows.",
        "code_command": "uv run --locked --extra notebook python tools/explain_final.py",
        "model_sha256": hashes,
        "primary_stream_sha256": STREAM_SHA,
        "intervals": bounds,
        "shap_protocol": {
            "n": GLOBAL,
            "sample": "Uniform over all validation observation rows without replacement",
            "seed": SEED,
            "implementation": "CatBoost native path-dependent TreeSHAP",
            "units": "log odds, aggregation by mean absolute contribution",
            "maximum_additivity_error": shap_checks,
        },
        "lime_protocol": {
            "method": "lime.lime_tabular.LimeTabularExplainer 0.2.0.1 with quartile discretization; all input features.",
            "background": "Uniform sample without replacement from early train only",
            "seed": SEED,
            "background_n": BACKGROUND,
            "local_fit": LOCAL,
            "local_check": LIME_CHECK,
            "check_bin_seed": SEED + 1,
            "kernel": "LIME default sqrt(exp(-distance^2/width^2)); Euclidean on bin agreements, width = 0.75 * sqrt(d).",
            "inputs": "Binary agreement with the anchor's training-quartile bin for each raw feature; missing gaps encoded at -1 for discretization and restored before CatBoost scoring.",
            "output": "Black-box return probability; signed coefficient for matching the named interval.",
            "fidelity": "Weighted R2 on LIME fit and on independent sampled bins; held-out weighted RMSE and anchor error in probability units.",
            "limitations": "Independent marginal perturbations can create impossible count combinations. Surrogate probabilities are unconstrained. Each model uses its own feature space. Neither method identifies causal effects.",
        },
        "case_rule": "Seed 42, draw one validation FP then one validation FN of article model at probability >=0.5, in batch and token order.",
        "global_shap": global_shap,
        "cases": cases,
        "validation_groups": groups,
    }


def main() -> None:
    """Run the interpretation protocol using the repository artifacts and pinned inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("reports/final-explanations.json"))
    args = parser.parse_args()
    _write_json(args.output, run(args.cache, args.artifacts))


if __name__ == "__main__":
    main()
