"""Evaluate the frozen article model on the official WikiText-103 raw test split."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Any

import joblib
import numpy as np
import pyarrow.parquet as pq
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

from token_reuse.article_study import _features
from token_reuse.cache import simulate
from token_reuse.continuation import evaluation_rows
from token_reuse.data import DATA_REVISION, FEATURES, TOKENIZER_SHA, TOKENIZER_URL, Array, asset, file_sha
from token_reuse.dispersion import COLUMN_NAMES, build_dispersion
from token_reuse.documents import encode_document_rows
from token_reuse.models import _log_input
from token_reuse.queue_study import _write_json

SOURCE_URL = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{DATA_REVISION}/wikitext-103-raw-v1/test-00000-of-00001.parquet"
TEST_SHA = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
ARTICLE_ENSEMBLE_SHA = "097ff3f9355b3fea645d3c232847aa3be16204370d88b9dc6ebe7ffe0fe7bcef"
BATCH_SIZE = 1024
HORIZON = 100
START = HORIZON - 1
Report = dict[str, Any]


def ensemble_digest(model: CatBoostClassifier) -> str:
    """Identify the predictive trees, borders and link scale independently of CBM training metadata."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.json"
        model.save_model(str(path), format="json")
        parameters = json.loads(path.read_bytes())
    del parameters["model_info"]
    canonical = json.dumps(parameters, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(canonical).hexdigest()


def official_rows(cache: Path) -> tuple[dict[str, Array], Report]:
    """Build batches from the whole official test file with an empty causal history."""
    test = asset(cache, "test.parquet", SOURCE_URL, TEST_SHA)
    tokenizer = asset(cache, "qwen2-tokenizer.json", TOKENIZER_URL, TOKENIZER_SHA)
    table = pq.read_table(test)
    if table.column_names != ["text"]:
        raise ValueError("Expected the original one-column WikiText schema")
    raw = table["text"].to_pylist()
    texts = [line.rstrip("\n") for line in raw if line is not None and line.strip()]
    stream, headings = encode_document_rows(texts, tokenizer)
    full_batches, tail = divmod(len(stream), BATCH_SIZE)
    stop = full_batches - HORIZON
    if stop <= START:
        raise ValueError("Test split cannot support complete input and label windows")
    rows = evaluation_rows(stream, 0, stop)
    cutoff = stop * BATCH_SIZE
    offsets, extra = build_dispersion(stream[:cutoff], headings[headings < cutoff])
    if len(offsets) != stop + 1 or not np.array_equal(np.diff(offsets), np.bincount(rows["batch"])):
        raise ValueError("Article features do not align with token observations")
    rows["x"] = _features(rows["x"], extra)
    return rows, {
        "source": SOURCE_URL,
        "revision": DATA_REVISION,
        "parquet_sha256": TEST_SHA,
        "tokenizer_sha256": TOKENIZER_SHA,
        "tokens_int32_sha256": hashlib.sha256(stream.tobytes()).hexdigest(),
        "rows": len(raw),
        "nonblank_rows": len(texts),
        "tokens": len(stream),
        "full_batches": full_batches,
        "discarded_tail_tokens": tail,
        "article_boundaries": len(headings),
        "feature_order": [*FEATURES, *COLUMN_NAMES],
    }


def score_trace(batch: Array, predict: Callable[[slice], Array]) -> tuple[Array, Report]:
    """Score each chronological batch and time predictions with full histories after batch 98."""
    boundaries = np.r_[0, np.flatnonzero(np.diff(batch)) + 1, len(batch)]
    scores = np.empty(len(batch), dtype=np.float64)
    timings = []
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        span = slice(left, right)
        begin = perf_counter_ns()
        scores[span] = predict(span)
        elapsed = (perf_counter_ns() - begin) / 1_000
        if batch[left] >= START:
            timings.append(elapsed)
    return scores, {"predict_median_us": float(np.median(timings)), "predict_p95_us": float(np.percentile(timings, 95))}


def slice_metrics(y: Array, predictions: dict[str, Array], mask: Array) -> Report:
    """Summarize one prespecified set of observations with optional probability-threshold diagnostics."""
    yy = y[mask]
    n = len(yy)
    result: Report = {
        "observations": n,
        "positives": int(yy.sum()),
        "prevalence": float(yy.mean()) if n else None,
        "models": {},
    }
    for model, all_scores in predictions.items():
        scores = all_scores[mask]
        measure: Report = {
            "ap": float(average_precision_score(yy, scores)) if yy.any() else None,
            "brier": None,
        }
        if model != "frequency" and n:
            pred = scores >= 0.5
            measure.update(
                brier=float(brier_score_loss(yy, scores)),
                false_positives=int(np.sum((yy == 0) & pred)),
                false_negatives=int(np.sum((yy == 1) & ~pred)),
            )
        result["models"][model] = measure
    return result


def extreme_errors(rows: dict[str, Array], pred: Array, tokenizer: Tokenizer) -> list[Report]:
    """Return one most confident false positive and false negative, breaking ties in row order."""
    out = []
    for true, label in ((0, "false_positive"), (1, "false_negative")):
        ix = np.flatnonzero((rows["y"] == true) & ((pred >= 0.5) != true))
        if not len(ix):
            continue
        i = ix[np.argmax(pred[ix]) if true == 0 else np.argmin(pred[ix])]
        token = int(rows["token"][i])
        out.append(
            {
                "error": label,
                "row": int(i),
                "target": true,
                "probability": float(pred[i]),
                "batch": int(rows["batch"][i]),
                "token_id": token,
                "piece": tokenizer.decode([token], skip_special_tokens=False),
                "count_now": int(rows["x"][i, 0]),
                "count_total": int(rows["x"][i, 3]),
            }
        )
    return out


def run(cache: Path, article_model: Path, models: Path, arrays: Path | None = None) -> Report:
    """Evaluate fixed models and optionally write the aligned complete-history test observations."""
    article, cat6 = CatBoostClassifier(), CatBoostClassifier()
    article.load_model(str(article_model))
    cat6.load_model(str(models / "cat6.cbm"))
    logistic = joblib.load(models / "logistic.joblib")
    signature = ensemble_digest(article)
    if signature != ARTICLE_ENSEMBLE_SHA:
        raise ValueError("The article trees differ from the previously frozen validation winner")
    rows, data = official_rows(cache)
    batch, x = rows["batch"], rows["x"]
    stop = data["full_batches"] - HORIZON
    kept = batch >= START
    scorers: dict[str, Callable[[slice], Array]] = {
        "frequency": lambda span: x[span, 3] / (batch[span].astype(np.float64) + 1),
        "logistic": lambda span: logistic.predict_proba(_log_input(x[span, :6]))[:, 1],
        "cat6": lambda span: cat6.predict_proba(x[span, :6], thread_count=1)[:, 1],
        "article": lambda span: article.predict_proba(x[span], thread_count=1)[:, 1],
    }
    selected = {name: rows[name][kept] for name in ("x", "batch", "token", "y")}
    y = selected["y"]
    predictions: dict[str, Array] = {}
    stats: dict[str, Report] = {}
    with threadpool_limits(limits=1):
        for name, predict in scorers.items():
            score, timing = score_trace(batch, predict)
            if not np.all(np.isfinite(score)):
                raise ValueError(f"{name} produced nonfinite scores")
            predictions[name] = score[kept]
            priority = x[:, 3] if name == "frequency" else score
            stats[name] = timing
            for capacity in (2048, 2016) if name == "article" else (2048,):
                replay = simulate(
                    batch, rows["token"], priority, rows["known_before"], capacity=capacity, warmup_batches=START
                )
                assert (
                    replay["requests"] == len(y)
                    and replay["first_measured_batch"] == START
                    and replay["stop_batch_exclusive"] == stop
                )
                replay.pop("blocks")
                stats[name][f"cache_{capacity}"] = replay
    overall = slice_metrics(y, predictions, np.ones(len(y), dtype=bool))
    for name, measures in overall.pop("models").items():
        stats[name].update(measures)
    counts, t = selected["x"][:, 3], selected["batch"]
    middle = START + (stop - START) // 2
    groups = {
        name: slice_metrics(y, predictions, mask)
        for name, mask in {
            "rare_1_10": counts <= 10,
            "medium_11_100": (counts > 10) & (counts <= 100),
            "common_over_100": counts > 100,
            "early": t < middle,
            "late": t >= middle,
        }.items()
    }
    if arrays is not None:
        arrays.mkdir(parents=True, exist_ok=True)
        for key, values in {**selected, **{f"{k}_score": v for k, v in predictions.items()}}.items():
            np.save(arrays / f"{key}.npy", values, allow_pickle=False)
    return {
        "command": "uv run --locked python tools/evaluate_official_test.py",
        "protocol": {
            "model_selection": "14-feature article CatBoost frozen before accessing official test labels.",
            "history": "Start from an empty test-only history. One row per distinct token after each 1024-token batch.",
            "target": "At least one reoccurrence in the next 100 complete batches, excluding the current batch.",
            "ap": "Uninterpolated average precision on all observations with complete input and label windows.",
            "cache": "Empty GPU cache and no initialized host states at test start. Replay batches 0..98 as warmup "
            "using only the history seen so far, then measure exactly the same observations as AP. "
            "Two FP32 moments of width 896. No final flush.",
            "rule": "Cumulative count/(batch+1) ranks examples across time. For retention compare cumulative counts on one clock.",
            "timing": "Single-thread CPU scoring per preassembled batch including model input transformations, excluding "
            "feature construction and simulator replay. The 99 prefix calls prime the predictors.",
            "errors": "Descriptive threshold 0.5. Highest-scoring false positive and lowest-scoring false negative; "
            "the first chronological row wins a tie. Cohorts and two time halves are descriptive and dependent.",
        },
        "data": data,
        "cohort": {"start": START, "stop": stop, "midpoint": middle, **overall},
        "weights": {
            "article_cbm_sha256": file_sha(article_model),
            "article_ensemble_sha256": signature,
            "cat6_cbm_sha256": file_sha(models / "cat6.cbm"),
            "logistic_joblib_sha256": file_sha(models / "logistic.joblib"),
        },
        "models": stats,
        "groups": groups,
        "errors": extreme_errors(
            selected, predictions["article"], Tokenizer.from_file(str(cache / "qwen2-tokenizer.json"))
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument("--article-model", type=Path, default=Path("artifacts/article-selection/selected.cbm"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--arrays", type=Path, default=Path("artifacts/final-test"))
    parser.add_argument("--output", type=Path, default=Path("reports/final-test.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _write_json(args.output, run(args.cache, args.article_model, args.models, args.arrays))
    logging.info("Wrote %s", args.output)
