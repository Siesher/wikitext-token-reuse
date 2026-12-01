"""Measure delayed return labels beyond the existing article-dispersion CatBoost.

From the repository root, run `uv run --locked python tools/evaluate_article_return_history.py`.
Both evaluation windows and the alternative cache capacity are fixed before training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from catboost import CatBoostClassifier

from token_reuse.article_study import BATCH_SIZE, _features
from token_reuse.cache import simulate
from token_reuse.continuation import evaluation_rows
from token_reuse.data import FEATURES, Array, split_bounds
from token_reuse.dispersion import COLUMN_NAMES, build_dispersion
from token_reuse.queue_study import _write_json
from token_reuse.return_history import RETURN_HISTORY_FEATURES, return_history_features
from token_reuse.return_history_study import TRANSFER_WINDOW, build_streams, evaluate_scores, score_batches

LOG = logging.getLogger(__name__)
ARTICLE_REFERENCE = Path(__file__).resolve().parents[1] / "reports" / "article-prediction.json"
SMALL_CACHE = 2016


def run(cache: Path) -> dict[str, Any]:
    """Reuse the two registered corpora and compare the published article inputs with three more inputs."""
    reference = json.loads(ARTICLE_REFERENCE.read_text(encoding="utf-8"))["study"]
    primary_reference = reference["models"]["article"]["periods"]["primary"]
    config = reference["config"]
    tables: dict[str, dict[str, Array]] = {}
    source: dict[str, Any] = {}
    for name, (tokens, headings) in build_streams(cache).items():
        if name == "primary":
            ranges = split_bounds(len(tokens) // BATCH_SIZE)
            periods = {"train": ranges["train"], "primary": ranges["valid"]}
        else:
            periods = {"transfer": TRANSFER_WINDOW}
        cutoff = max(stop for _, stop in periods.values()) * BATCH_SIZE
        offsets, features = build_dispersion(tokens[:cutoff], headings[headings < cutoff])
        source[name] = {
            "tokens_sha256": hashlib.sha256(memoryview(tokens)).hexdigest(),
            "article_offsets_sha256": hashlib.sha256(memoryview(headings)).hexdigest(),
            "periods_half_open": periods,
        }
        for split, (start, stop) in periods.items():
            LOG.info("Preparing %s starting at batch %d", split, start)
            rows = evaluation_rows(tokens, start, stop)
            rows["article"] = _features(rows.pop("x"), features[offsets[start] : offsets[stop]])
            rows["mature"] = return_history_features(tokens, rows["batch"], rows["token"])
            tables[split] = rows
        del offsets, features

    results: dict[str, Any] = {}
    for variant in ("article", "article_with_return_history"):
        inputs = {
            split: rows["article"] if variant == "article" else _features(rows["article"], rows["mature"])
            for split, rows in tables.items()
        }
        model = CatBoostClassifier(**config)
        LOG.info("Fitting %s on the early first shard", variant)
        model.fit(inputs["train"], tables["train"]["y"], verbose=False)
        periods_result = {}
        for split in ("primary", "transfer"):
            rows = tables[split]
            scores, timing = score_batches(model, inputs[split], rows["batch"])
            metrics = evaluate_scores(rows, scores)
            metrics["inference"] = timing
            metrics["cache_2016"] = simulate(
                rows["batch"], rows["token"], scores, rows["known_before"], capacity=SMALL_CACHE
            )
            periods_result[split] = metrics
        results[variant] = periods_result
        del inputs

    baseline = results["article"]["primary"]
    if not np.isclose(baseline["ap"], primary_reference["ap"], rtol=0, atol=1e-12):
        raise RuntimeError("The published primary article CatBoost AP was not reproduced")
    if baseline["cache"]["traffic_bytes"] != primary_reference["cache"]["2048"]["traffic_bytes"]:
        raise RuntimeError("The published primary article cache replay was not reproduced")
    return {
        "command": "uv run --locked python tools/evaluate_article_return_history.py",
        "source": source,
        "training_pairs": len(tables["train"]["y"]),
        "config": config,
        "article_inputs": [*FEATURES, *COLUMN_NAMES],
        "extra_inputs": list(RETURN_HISTORY_FEATURES),
        "cache_protocol": (
            "Both capacities use token_reuse.cache.simulate with the most recent probability for each row, "
            "an initially empty device cache, initialized host state for tokens seen before the window, "
            "two FP32 moments of width 896 and 100 warmup batches."
        ),
        "primary_article_reference": {
            "ap": primary_reference["ap"],
            "traffic_bytes_2048": primary_reference["cache"]["2048"]["traffic_bytes"],
        },
        "results": results,
    }


def main() -> None:
    """Recreate both corpora from pinned sources and write the paired study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument("--output", type=Path, default=Path("reports/article-return-history.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    _write_json(args.output, run(args.cache))


if __name__ == "__main__":
    main()
