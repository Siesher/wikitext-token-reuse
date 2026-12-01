"""Select an article-aware CatBoost on early first-shard batches and transfer the frozen choice.

Run from the repository root with `uv run --locked python tools/select_article_model.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

from token_reuse.article_study import BATCH_SIZE, HORIZON, _features
from token_reuse.cache import simulate
from token_reuse.continuation import evaluation_rows
from token_reuse.data import FEATURES, Array, file_sha, split_bounds
from token_reuse.dispersion import COLUMN_NAMES, build_dispersion
from token_reuse.queue_study import _write_json
from token_reuse.return_history_study import build_streams, evaluate_scores, score_batches

LOG = logging.getLogger(__name__)
ARTICLE_REFERENCE = Path(__file__).resolve().parents[1] / "reports" / "article-prediction.json"
INNER_TRAIN = (99, 6400)
INNER_VALID = (6500, 8041)
TRANSFER = (15500, 16500)
RECIPES = {
    "original": {"iterations": 128, "depth": 6, "learning_rate": 0.12},
    "depth7": {"iterations": 384, "depth": 7, "learning_rate": 0.08},
    "depth8": {"iterations": 512, "depth": 8, "learning_rate": 0.08},
}


def article_tables(tokens: Array, headings: Array, windows: dict[str, tuple[int, int]]) -> dict[str, dict[str, Array]]:
    """Construct canonical six inputs and the same eight causal article features for each window."""
    cutoff = max(stop for _, stop in windows.values()) * BATCH_SIZE
    if cutoff + HORIZON * BATCH_SIZE > tokens.size:
        raise ValueError("Incomplete target horizon")
    offsets, article = build_dispersion(tokens[:cutoff], headings[headings < cutoff])
    tables = {}
    for key, (start, stop) in windows.items():
        rows = evaluation_rows(tokens, start, stop)
        rows["x"] = _features(rows["x"], article[offsets[start] : offsets[stop]])
        tables[key] = rows
    return tables


def fit_model(params: dict[str, Any], features: Array, labels: Array) -> tuple[CatBoostClassifier, float]:
    """Fit the specified model without early stopping or access to the evaluation data."""
    model = CatBoostClassifier(**params)
    begin = perf_counter()
    model.fit(features, labels, verbose=False)
    return model, perf_counter() - begin


def save_selected(
    model: CatBoostClassifier,
    destination: Path,
    checked_rows: list[tuple[Array, Array]],
) -> dict[str, Any]:
    """Publish a local CBM only after its restored predictions match all outer evaluations."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        path = Path(staging) / "selected.cbm"
        model.save_model(str(path))
        restored = CatBoostClassifier()
        restored.load_model(str(path))
        for features, expected in checked_rows:
            loaded = restored.predict_proba(features, thread_count=1)[:, 1]
            if not np.array_equal(expected, loaded):
                raise ValueError("Restored model scores differ from in-memory predictions")
        digest = file_sha(path)
        path.replace(destination)
    return {
        "path": str(destination),
        "sha256": digest,
        "format": "CatBoost CBM",
        "feature_order": [*FEATURES, *COLUMN_NAMES],
        "reload_verified_observations": sum(len(expected) for _, expected in checked_rows),
    }


def frequency_benchmark(rows: dict[str, Array]) -> dict[str, Any]:
    """Score observations by cumulative rate and use cumulative counts for cache ordering."""
    scores = rows["x"][:, 3].astype(np.float64) / (rows["batch"] + 1)
    return {
        "observations": len(scores),
        "positives": int(rows["y"].sum()),
        **evaluate_scores(rows, scores, probability=False),
    }


def run(cache: Path, model_output: Path) -> dict[str, Any]:
    """Choose one recipe by internal AP and evaluate it alongside the original article CatBoost."""
    reference = json.loads(ARTICLE_REFERENCE.read_text(encoding="utf-8"))["study"]
    shared = reference["config"]
    reference_metrics = reference["models"]["article"]["periods"]["primary"]
    for key, value in RECIPES["original"].items():
        if shared[key] != value:
            raise ValueError(f"Original {key} differs from the preregistered reference")

    streams = build_streams(cache)
    bounds = split_bounds(len(streams["primary"][0]) // BATCH_SIZE)
    if INNER_TRAIN[0] != bounds["train"][0] or INNER_VALID[0] - INNER_TRAIN[1] < HORIZON:
        raise ValueError("Inner validation requires the complete purged chronological training prefix")
    if INNER_VALID[1] + HORIZON > bounds["train"][1]:
        raise ValueError("Inner validation labels must end inside the outer training interval")
    tokens, headings = streams["primary"]
    tables = article_tables(tokens, headings, {"train": bounds["train"], "primary": bounds["valid"]})
    train = tables["train"]
    batches = train["batch"]
    end_train, start_valid, end_valid = np.searchsorted(batches, [INNER_TRAIN[1], *INNER_VALID])
    fit_x, fit_y = train["x"][:end_train], train["y"][:end_train]
    val_x, val_y = train["x"][start_valid:end_valid], train["y"][start_valid:end_valid]
    selection: dict[str, Any] = {}
    for name, recipe in RECIPES.items():
        LOG.info("Inner fit: %s", name)
        model, seconds = fit_model({**shared, **recipe}, fit_x, fit_y)
        scores = model.predict_proba(val_x, thread_count=1)[:, 1]
        selection[name] = {"ap": float(average_precision_score(val_y, scores)), "fit_seconds": seconds}
        del model
    winner = max(RECIPES, key=lambda recipe: selection[recipe]["ap"])
    LOG.info("Selected %s by inner AP", winner)
    tokens, headings = streams["transfer"]
    tables.update(article_tables(tokens, headings, {"transfer": TRANSFER}))

    results: dict[str, Any] = {}
    selected_asset = {}
    for name in dict.fromkeys(("original", winner)):
        LOG.info("Outer fit: %s", name)
        model, seconds = fit_model({**shared, **RECIPES[name]}, train["x"], train["y"])
        periods = {}
        checked_rows: list[tuple[Array, Array]] = []
        for split in ("primary", "transfer"):
            rows = tables[split]
            scores, timing = score_batches(model, rows["x"], rows["batch"])
            metrics = evaluate_scores(rows, scores)
            periods[split] = {
                "observations": len(scores),
                "positives": int(rows["y"].sum()),
                "predict_one_batch": timing,
                **metrics,
            }
            if name == winner:
                checked_rows.append((rows["x"], scores))
                periods[split]["cache_2016"] = simulate(
                    rows["batch"], rows["token"], scores, rows["known_before"], capacity=2016
                )
        results[name] = {"fit_seconds": seconds, "periods": periods}
        if name == winner:
            selected_asset = save_selected(model, model_output, checked_rows)
    original = results["original"]["periods"]["primary"]
    if not np.isclose(original["ap"], reference_metrics["ap"], rtol=0, atol=1e-12):
        raise RuntimeError("The original article CatBoost AP was not reproduced")
    if original["cache"]["traffic_bytes"] != reference_metrics["cache"]["2048"]["traffic_bytes"]:
        raise RuntimeError("The original article cache traffic was not reproduced")

    return {
        "command": "uv run --locked python tools/select_article_model.py",
        "tokens_sha256": {shard: hashlib.sha256(memoryview(ids)).hexdigest() for shard, (ids, _) in streams.items()},
        "headings_sha256": {
            shard: hashlib.sha256(memoryview(headings)).hexdigest() for shard, (_, headings) in streams.items()
        },
        "features": [*FEATURES, *COLUMN_NAMES],
        "shared_settings": {key: value for key, value in shared.items() if key not in RECIPES["original"]},
        "recipes_in_tiebreak_order": RECIPES,
        "windows_half_open": {"inner_train": INNER_TRAIN, "inner_valid": INNER_VALID, **bounds, "transfer": TRANSFER},
        "counts": {
            "inner_train": {"observations": len(fit_y), "positives": int(fit_y.sum())},
            "inner_valid": {"observations": len(val_y), "positives": int(val_y.sum())},
            "full_train": {"observations": len(train["y"]), "positives": int(train["y"].sum())},
        },
        "selection_rule": "Maximum non-interpolated average precision on the inner validation, first recipe on ties.",
        "cache_protocol": "Warm up an empty cache for 100 batches; measure the remaining requests at 2048 slots. "
        "Also test the selected model at the fixed 2016-slot budget. Each slot contains 7168 bytes.",
        "timing_scope": "Batch-at-a-time predict_proba on one CPU thread after 16 warmup calls, preassembled inputs.",
        "inner_results": selection,
        "selected_recipe": winner,
        "selected_model": selected_asset,
        "outer_results": results,
        "frequency_control": {split: frequency_benchmark(tables[split]) for split in ("primary", "transfer")},
    }


def main() -> None:
    """Parse locations and write the model-selection report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument("--output", type=Path, default=Path("reports/article-model-selection.json"))
    parser.add_argument("--model-output", type=Path, default=Path("artifacts/article-selection/selected.cbm"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    _write_json(args.output, run(args.cache, args.model_output))


if __name__ == "__main__":
    main()
