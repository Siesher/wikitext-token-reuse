"""Transfer the locked 15-feature model and cache capacities to official WikiText validation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from cold_start import estimate_prior
from context_budget import BASE_K, WIDTH, _features, _train
from context_data import WARMUP, _digest, load_reference
from context_metrics import replay
from context_study import HERE
from holdout import SOURCE, VALIDATION_SHA
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from token_reuse.article_study import BATCH_SIZE, HORIZON
from token_reuse.article_study import _features as article_features
from token_reuse.continuation import evaluation_rows
from token_reuse.data import TOKENIZER_SHA, TOKENIZER_URL, asset, file_sha
from token_reuse.dispersion import build_dispersion
from token_reuse.documents import encode_document_rows

SELECTED_K = 1968
LOG = logging.getLogger(__name__)
Record = dict[str, Any]


def run(cache: Path, arrays: Path | None, validation: Path | None) -> Record:
    """Reproduce the legacy validation control, then test the fixed model and capacities."""
    holdout = HERE / "holdout.json"
    budget = HERE / "context_budget.json"
    original = json.loads(holdout.read_bytes())
    if json.loads(budget.read_bytes())["selected_k"] != SELECTED_K:
        raise ValueError("Selected capacity differs from the frozen calibration result")
    path = validation or asset(cache, "validation.parquet", SOURCE, VALIDATION_SHA)
    if file_sha(path) != VALIDATION_SHA:
        raise ValueError("Unexpected validation parquet sha256")
    table = pq.read_table(path)
    if table.column_names != ["text"]:
        raise ValueError("Unexpected validation schema")
    texts = [row.rstrip("\n") for row in table["text"].to_pylist() if row is not None and row.strip()]
    tokenizer = asset(cache, "qwen2-tokenizer.json", TOKENIZER_URL, TOKENIZER_SHA)
    stream, headings = encode_document_rows(texts, tokenizer)
    if _digest(stream) != original["tokens_int32_sha256"] or _digest(headings) != original["boundaries_sha256"]:
        raise ValueError("Validation token or boundary stream differs from the original study")
    stop = len(stream) // BATCH_SIZE - HORIZON
    expected = original["episode"]["periods"]["main"]
    if [WARMUP, stop] != expected["local_batches_half_open"]:
        raise ValueError("Different evaluation period from the original study")
    rows = evaluation_rows(stream, 0, stop)
    left = stop * BATCH_SIZE
    offsets, extra = build_dispersion(stream[:left], headings[headings < left])
    batch, token = rows["batch"], rows["token"]
    if not np.array_equal(np.diff(offsets), np.bincount(batch)):
        raise ValueError("Article features do not align with evaluation rows")
    rows["article_x"] = article_features(rows["x"], extra)
    mask = batch >= WARMUP
    labels = rows["y"][mask]
    if len(labels) != expected["requests"] or int(labels.sum()) != expected["positives"]:
        raise ValueError("Validation label counts differ from the original study")
    primary, article_heads = load_reference(cache, arrays)
    prior = estimate_prior(primary)

    def measure(scores: np.ndarray, k: int) -> Record:
        detail = replay(batch, token, scores, scores, warmup=WARMUP, capacity=k, width=WIDTH)
        keys = ("requests", "hits", "misses", "hit_rate", "h2d_bytes", "d2h_bytes", "traffic_bytes")
        return {key: detail[key] for key in keys}

    static = prior[token]
    ap_control = float(average_precision_score(labels, static[mask]))
    traffic_control = measure(static, BASE_K)
    known = expected["policies"]["static_prior"]
    if abs(ap_control - known["average_precision"]) > 1e-12 or any(
        traffic_control[k] != v for k, v in known["cache"][str(BASE_K)].items()
    ):
        raise ValueError("Could not reproduce official-validation static-prior AP and cache traffic")
    LOG.info("Verified static AP and both transfer directions. Fitting the locked model.")
    model = _train(primary, article_heads, prior)
    predictions = model.predict_proba(_features(rows, prior), thread_count=1)[:, 1]
    ap_model = float(average_precision_score(labels, predictions[mask]))
    cache_metrics: Record = {}
    for k in (SELECTED_K, BASE_K):
        counts = measure(predictions, k)
        counts["delta_traffic_percent_vs_static2048"] = 100 * (
            counts["traffic_bytes"] / traffic_control["traffic_bytes"] - 1
        )
        cache_metrics[str(k)] = counts
    return {
        "source": SOURCE,
        "source_sha256": VALIDATION_SHA,
        "tokenizer_sha256": TOKENIZER_SHA,
        "tokens_sha256": _digest(stream),
        "headings_sha256": _digest(headings),
        "capacity_selection_sha256": file_sha(budget),
        "legacy_holdout_sha256": file_sha(holdout),
        "evaluation_batches_half_open": [WARMUP, stop],
        "observations": len(labels),
        "positives": int(labels.sum()),
        "scored_batches": stop - WARMUP,
        "future_horizon_batches": HORIZON,
        "official_test_used": False,
        "static_prior": {"average_precision": ap_control, "cache": {str(BASE_K): traffic_control}},
        "history_prior": {"average_precision": ap_model, "cache": cache_metrics},
        "delta_average_precision": ap_model - ap_control,
    }


def main() -> None:
    """Run on a checksum-verified local copy or fetch the pinned official validation file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument("--arrays", type=Path)
    parser.add_argument("--validation-parquet", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "context_validation.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=1):
        result = run(args.cache, args.arrays, args.validation_parquet)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
