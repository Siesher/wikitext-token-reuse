"""Evaluate completed recurrence outcomes on the original WikiText stream and a later second-shard window."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, perf_counter_ns
from typing import Any

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, brier_score_loss

from .article_study import BATCH_SIZE, HORIZON, _features
from .cache import simulate
from .continuation import evaluation_rows
from .data import (
    FEATURES,
    PARQUET_SHA,
    PARQUET_URL,
    STREAM_SHA,
    TOKENIZER_SHA,
    TOKENIZER_URL,
    Array,
    asset,
    read_rows,
    split_bounds,
)
from .documents import encode_document_rows
from .queue_study import SECOND_SHA, SECOND_URL, _write_json
from .return_history import RETURN_HISTORY_FEATURES, return_history_features

LOG = logging.getLogger(__name__)
TRANSFER_WINDOW = (13_000, 15_000)
KNOWN_PREFIX_TOKENS = 12_753_439
KNOWN_PREFIX_SHA = "5549ebd645f516fd614c22f15cbcf6cbd8c37fe54297e3181098288b805d55e2"
TRANSFER_ROWS = 160_000
TRANSFER_BREAKS = (55_000, 80_000, 95_000, 120_000)
Record = dict[str, Any]
Table = dict[str, Array]


def build_streams(cache: Path) -> dict[str, tuple[Array, Array]]:
    """Encode the original 100,000 rows and a second-shard prefix, preserving both verified tokenizations."""
    tokenizer = asset(cache, "qwen2-tokenizer.json", TOKENIZER_URL, TOKENIZER_SHA)
    streams = {}
    for key, name, url, digest, limit, breaks in (
        ("primary", "train.parquet", PARQUET_URL, PARQUET_SHA, 100_000, (80_000,)),
        ("transfer", "train-second.parquet", SECOND_URL, SECOND_SHA, TRANSFER_ROWS, TRANSFER_BREAKS),
    ):
        texts, _ = read_rows([asset(cache, name, url, digest)], limit)
        stream, headings = encode_document_rows(texts, tokenizer, chunk_breaks=breaks)
        reference = stream if key == "primary" else stream[:KNOWN_PREFIX_TOKENS]
        if hashlib.sha256(memoryview(reference)).hexdigest() != (STREAM_SHA if key == "primary" else KNOWN_PREFIX_SHA):
            raise ValueError(f"{key} differs from its previously published token stream")
        streams[key] = (stream, headings)
    if (
        not KNOWN_PREFIX_TOKENS
        <= TRANSFER_WINDOW[0] * BATCH_SIZE
        < (TRANSFER_WINDOW[1] + HORIZON) * BATCH_SIZE
        <= len(streams["transfer"][0])
    ):
        raise ValueError("The transfer window must follow the verified prefix and have a complete target horizon")
    return streams


def score_batches(model: CatBoostClassifier, features: Array, batch: Array) -> tuple[Array, Record]:
    """Score one preassembled batch at a time on one CPU thread after sixteen warm-up calls."""
    offsets = np.r_[0, np.flatnonzero(np.diff(batch)) + 1, len(batch)]
    spans = list(zip(offsets[:-1], offsets[1:], strict=True))
    for start, stop in spans[:16]:
        model.predict_proba(features[start:stop], thread_count=1)
    scores = np.empty(len(features), dtype=np.float64)
    timings = []
    for start, stop in spans:
        begin = perf_counter_ns()
        scores[start:stop] = model.predict_proba(features[start:stop], thread_count=1)[:, 1]
        timings.append((perf_counter_ns() - begin) / 1_000)
    return scores, {"median_us": float(np.median(timings)), "p95_us": float(np.percentile(timings, 95))}


def evaluate_scores(rows: Table, scores: Array, *, probability: bool = True) -> Record:
    """Replay the same warm cache interval for each policy and evaluate AP on complete evaluation windows.

    Non-probabilistic inputs are the normalized cumulative-frequency ranking. The corresponding cache
    uses lifetime counts, so every retained token is compared at the same simulated clock time.
    """
    y, batch = rows["y"], rows["batch"]
    priorities = scores if probability else rows["x"][:, 3]
    cache = simulate(
        batch, rows["token"], priorities, rows["known_before"], capacity=2048, width=896, warmup_batches=100
    )
    ap_blocks = []
    for block in cache["blocks"]:
        left, right = np.searchsorted(batch, [block["first_batch"], block["stop_batch_exclusive"]])
        ap_blocks.append(float(average_precision_score(y[left:right], scores[left:right])))
    return {
        "ap": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)) if probability else None,
        "ap_blocks": ap_blocks,
        "cache": cache,
    }


def aligned_windows(
    streams: dict[str, tuple[Array, Array]],
) -> tuple[dict[str, Table], dict[str, Array], dict[str, float]]:
    """Build the same closed-label splits and extract past resolved outcomes for each observed token."""
    bounds = split_bounds(len(streams["primary"][0]) // BATCH_SIZE)
    tables, extras, seconds = {}, {}, {}
    for key, shard, (start, stop) in (
        ("train", "primary", bounds["train"]),
        ("primary", "primary", bounds["valid"]),
        ("transfer", "transfer", TRANSFER_WINDOW),
    ):
        stream = streams[shard][0]
        rows = evaluation_rows(stream, start, stop)
        begin = perf_counter()
        extras[key] = return_history_features(stream, rows["batch"], rows["token"])
        seconds[key] = perf_counter() - begin
        tables[key] = rows
    return tables, extras, seconds


def run(
    streams: dict[str, tuple[Array, Array]],
    tables: dict[str, Table],
    extras: dict[str, Array],
    build_seconds: dict[str, float],
    benchmark: Path,
) -> Record:
    """Train the frozen ablation and check that the primary baseline reproduces the published scores."""
    published = json.loads(benchmark.read_text(encoding="utf-8"))["models"]
    params = {k: v for k, v in published["cat6"]["parameters"].items() if k not in ("features", "catboost")}
    models: Record = {}
    for name, count in (("frequency", 0), ("cat6", 0), ("cat6_trials", 1), ("cat6_return_history", 3)):
        tree = None
        fit_seconds = None
        if name != "frequency":
            train = tables["train"]
            x = _features(train["x"], extras["train"][:, :count] if count else None)
            tree = CatBoostClassifier(**params)
            begin = perf_counter()
            tree.fit(x, train["y"], verbose=False)
            fit_seconds = perf_counter() - begin
        periods = {}
        for period in ("primary", "transfer"):
            rows = tables[period]
            timing = None
            if tree is None:
                scores = rows["x"][:, 3] / (rows["batch"].astype(np.float64) + 1)
            else:
                x = _features(rows["x"], extras[period][:, :count] if count else None)
                scores, timing = score_batches(tree, x, rows["batch"])
            metrics = evaluate_scores(rows, scores, probability=tree is not None)
            payload = io.BytesIO()
            np.save(payload, scores, allow_pickle=False)
            digest = hashlib.sha256(payload.getbuffer()).hexdigest()
            if period == "primary" and name in ("frequency", "cat6"):
                reference = published[name]
                if (
                    digest != reference["score_sha256"]
                    or metrics["cache"]["traffic_bytes"] != reference["cache"]["traffic_bytes"]
                ):
                    raise ValueError(f"{name} failed to reproduce the published primary scores or cache trace")
            periods[period] = {**metrics, "predict_one_batch": timing, "scores_npy_sha256": digest}
        models[name] = {
            "features": ["count_total", "batch"] if tree is None else [*FEATURES, *RETURN_HISTORY_FEATURES[:count]],
            "fit_seconds": fit_seconds,
            "periods": periods,
        }
        LOG.info("Finished %s", name)
    return {
        "command": "uv run --locked python -m token_reuse.return_history_study",
        "protocol": {
            "unit": "One unique input token ID in the current 1024-token batch.",
            "target": "At least one occurrence in the next 100 batches.",
            "features": "Only earlier observations whose entire 100-batch target window ends by the current batch.",
            "controls": "One fixed training recipe, no selection on either evaluation window. New stream resets token history.",
            "count_ablation": "Six baseline features plus the count of eligible previous observations; both rates omitted.",
            "frequency": "Lifetime count/(batch+1) for AP; lifetime count for cache priority. The rule has no Brier score.",
            "timing_scope": "Single-thread CPU prediction, preassembled features to probabilities; sixteen warm-up batches. No feature or cache maintenance time included.",
            "cache": "Empty GPU cache per period, two FP32 moments of width 896, capacity 2048, first 100 batches for warm-up. Sorted token-ID tie breaks; no final flush.",
            "ap_blocks": "Descriptive AP for each chronological cache block after warm-up, in cache.blocks order. Targets can overlap between blocks.",
            "catboost_params": params,
        },
        "sources": {
            "primary_parquet_sha256": PARQUET_SHA,
            "transfer_parquet_sha256": SECOND_SHA,
            "tokenizer_sha256": TOKENIZER_SHA,
            "transfer_verified_prefix_tokens": KNOWN_PREFIX_TOKENS,
            "transfer_verified_prefix_sha256": KNOWN_PREFIX_SHA,
            "primary_nonblank_rows": 100_000,
            "primary_chunk_breaks": [80_000],
            "transfer_nonblank_rows": TRANSFER_ROWS,
            "transfer_chunk_breaks": list(TRANSFER_BREAKS),
            "tokenizer_chunk_rows": 2048,
            "stream_int32_sha256": {key: hashlib.sha256(memoryview(s)).hexdigest() for key, (s, _) in streams.items()},
            "token_count": {key: len(s) for key, (s, _) in streams.items()},
        },
        "windows": {
            key: {
                "start": int(rows["batch"][0]),
                "stop": int(rows["batch"][-1]) + 1,
                "rows": len(rows["y"]),
                "positives": int(rows["y"].sum()),
            }
            for key, rows in tables.items()
        },
        "packages": {key: version(key) for key in ("catboost", "numpy", "scikit-learn", "tokenizers")},
        "extract_history_seconds": build_seconds,
        "models": models,
    }


def main() -> None:
    """Recreate both token streams and publish the complete CPU evaluation."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    cli.add_argument("--benchmark", type=Path, default=Path("reports/benchmark.json"))
    cli.add_argument("--output", type=Path, default=Path("reports/return-history.json"))
    args = cli.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    streams = build_streams(args.cache)
    tables, extras, timings = aligned_windows(streams)
    _write_json(args.output, run(streams, tables, extras, timings, args.benchmark))


if __name__ == "__main__":
    main()
