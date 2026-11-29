"""Reproduce the fixed WikiText document-dispersion and cache experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter, perf_counter_ns
from typing import Any

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

from .cache import simulate
from .continuation import evaluation_rows
from .data import (
    FEATURES,
    PARQUET_SHA,
    PARQUET_URL,
    STREAM_SHA,
    TOKEN_PARTS,
    TOKENIZER_SHA,
    TOKENIZER_URL,
    Array,
    asset,
    file_sha,
    read_rows,
    split_bounds,
)
from .dispersion import COLUMN_NAMES, build_dispersion
from .documents import encode_document_rows

LOG = logging.getLogger(__name__)
BATCH_SIZE = 1024
HORIZON = 100
CAPACITIES = (2048, 1984)
Record = dict[str, Any]
Period = tuple[int, int]
Table = dict[str, Array]
CONTINUATION_TOKENS = 13_777_585
CONTINUATION_SHA = "1f988989183c0c9884347d6fd98203550d6faadad8231cbe0db9b0dd3924e158"


def _stream(
    parquet: Path | None, tokenizer: Path | None, *, replicate: bool = False
) -> tuple[Array, Array, dict[str, Period], Record]:
    """Encode an immutable corpus prefix, preserving the exact coursework stream."""
    cache = Path.home() / ".cache" / "wikitext-token-reuse"
    path = parquet or asset(cache, "train.parquet", PARQUET_URL, PARQUET_SHA)
    tok = tokenizer or asset(cache, "qwen2-tokenizer.json", TOKENIZER_URL, TOKENIZER_SHA)
    if file_sha(path) != PARQUET_SHA or file_sha(tok) != TOKENIZER_SHA:
        raise ValueError("This protocol requires the pinned source shard and tokenizer.")
    rows, _ = read_rows([path], 150_000 if replicate else 130_000)
    stream, boundaries = encode_document_rows(rows, tok, chunk_breaks=(80_000, 100_000, 130_000))
    first = sum(n for n, _ in TOKEN_PARTS.values())
    if hashlib.sha256(memoryview(stream[:first])).hexdigest() != STREAM_SHA:
        raise ValueError("The first 100000 lines differ from the published benchmark.")
    n = len(stream) // BATCH_SIZE
    if hashlib.sha256(memoryview(stream[:CONTINUATION_TOKENS])).hexdigest() != CONTINUATION_SHA:
        raise ValueError("The first 130000 rows differ from the original continuation.")
    bounds = split_bounds(first // BATCH_SIZE)
    periods = {
        "train": bounds["train"],
        "primary": bounds["valid"],
        "continuation": ((first + BATCH_SIZE - 1) // BATCH_SIZE, CONTINUATION_TOKENS // BATCH_SIZE - HORIZON),
    }
    if replicate:
        periods["replication"] = ((CONTINUATION_TOKENS + BATCH_SIZE - 1) // BATCH_SIZE, n - HORIZON)
    meta = {
        "source_nonblank_rows": len(rows),
        "primary_rows": 100_000,
        "batch_size": BATCH_SIZE,
        "horizon": HORIZON,
        "full_batches": n,
        "token_count": len(stream),
        "training_source_sha256": PARQUET_SHA,
        "tokenizer_sha256": TOKENIZER_SHA,
        "primary_stream_sha256": STREAM_SHA,
        "combined_stream_sha256": hashlib.sha256(memoryview(stream)).hexdigest(),
        "heading_boundaries": len(boundaries),
        "periods_half_open": periods,
    }
    return stream, boundaries, periods, meta


def _features(x: Array, extra: Array | None) -> Array:
    """Use the same CatBoost numeric inputs and memory layout as the published baseline."""
    if extra is None:
        return np.asfortranarray(x, dtype=np.float32)
    if len(x) != len(extra):
        raise ValueError("Base and document observations are misaligned.")
    data = np.empty((len(x), x.shape[1] + extra.shape[1]), dtype=np.float32, order="F")
    data[:, : x.shape[1]], data[:, x.shape[1] :] = x, extra
    return data


def _evaluate(model: CatBoostClassifier, x: Array, table: Table) -> Record:
    """Score each observed batch and time CPU inference on preassembled features."""
    batch = table["batch"]
    offsets = np.r_[0, np.flatnonzero(np.diff(batch)) + 1, len(batch)]
    groups = list(zip(offsets[:-1], offsets[1:], strict=True))
    for start, stop in groups[:16]:
        model.predict_proba(x[start:stop], thread_count=1)
    scores = np.empty(len(x), dtype=np.float64)
    timings = []
    for start, stop in groups:
        begin = perf_counter_ns()
        scores[start:stop] = model.predict_proba(x[start:stop], thread_count=1)[:, 1]
        timings.append((perf_counter_ns() - begin) / 1000)
    ap = float(average_precision_score(table["y"], scores))
    if not np.isfinite(ap):
        raise ValueError("Nonfinite average precision.")
    cache = {}
    for k in CAPACITIES:
        result = simulate(batch, table["token"], scores, table["known_before"], capacity=k)
        blocks = result.pop("blocks")
        result["block_traffic_bytes"] = [b["traffic_bytes"] for b in blocks]
        cache[str(k)] = result
    return {
        "observations": len(x),
        "positives": int(table["y"].sum()),
        "ap": ap,
        "inference_median_us_per_batch": float(np.median(timings)),
        "inference_p95_us_per_batch": float(np.percentile(timings, 95)),
        "cache": cache,
    }


def _prediction(
    stream: Array, boundaries: Array, periods: dict[str, Period], threads: int, *, replicate: bool = False
) -> Record:
    """Fit all ablations once and evaluate using the same later periods and cache budgets."""
    training_end = periods["train"][1] * BATCH_SIZE
    training_boundaries = boundaries[boundaries < training_end]
    if len(training_boundaries) < 2:
        raise ValueError("Need two observed training headings to estimate document length.")
    length = int(round(np.diff(training_boundaries).mean()))
    tables = {key: evaluation_rows(stream, *bounds) for key, bounds in periods.items()}
    config = {
        "iterations": 128,
        "depth": 6,
        "learning_rate": 0.12,
        "border_count": 64,
        "loss_function": "Logloss",
        "random_seed": 42,
        "thread_count": threads,
        "task_type": "CPU",
        "allow_writing_files": False,
        "used_ram_limit": "5gb",
    }
    results: Record = {}
    feature_seconds: dict[str, float] = {}

    def run(name: str, names: tuple[str, ...], extras: dict[str, Array]) -> None:
        train = tables["train"]
        model = CatBoostClassifier(**config)
        LOG.info("Fitting %s", name)
        begin = perf_counter()
        model.fit(_features(train["x"], extras.get("train")), train["y"], verbose=False)
        fit_s = perf_counter() - begin
        measured = {
            key: _evaluate(model, _features(table["x"], extras.get(key)), table)
            for key, table in tables.items()
            if key != "train"
        }
        results[name] = {"features": [*FEATURES, *names], "fit_seconds": fit_s, "periods": measured}
        LOG.info("%s complete", name)

    run("cat6", (), {})
    designs = [("article", boundaries)]
    if replicate:
        from .length_control import shuffled_boundaries

        designs.append(("shuffled_lengths", shuffled_boundaries(boundaries, training_end, len(stream))))
    else:
        designs.extend(
            [
                ("grid", np.arange(length, len(stream), length)),
                ("shifted_grid", np.arange(length // 2, len(stream), length)),
            ]
        )
    for name, cuts in designs:
        begin = perf_counter()
        offsets, matrix = build_dispersion(stream, cuts)
        feature_seconds[name] = perf_counter() - begin
        extras = {key: matrix[offsets[start] : offsets[end]] for key, (start, end) in periods.items()}
        if name == "article" and not replicate:
            run("activity", COLUMN_NAMES[:2], {key: x[:, :2] for key, x in extras.items()})
        run(name, COLUMN_NAMES, extras)
        del matrix, extras
    return {
        "config": config,
        "pseudo_document_tokens": length,
        "training_complete_intervals": len(training_boundaries) - 1,
        "train_observations": len(tables["train"]["y"]),
        "train_positives": int(tables["train"]["y"].sum()),
        "build_features_seconds_for_entire_stream": feature_seconds,
        "inference_scope": "Single CPU thread per batch, preassembled features to host scores; 16 warm-up calls.",
        "models": results,
    }


def main() -> None:
    """Run one registered study and write aggregate measurements as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("prediction", "gate", "replication", "rerank", "queue", "queue-budgets"))
    parser.add_argument("--parquet", type=Path, help="Optional pinned first official training shard")
    parser.add_argument("--tokenizer-json", type=Path)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    replicate = args.study in ("replication", "rerank")
    stream, boundaries, periods, meta = _stream(args.parquet, args.tokenizer_json, replicate=replicate)
    evaluation = {k: bounds for k, bounds in periods.items() if k != "train"}
    if args.study in ("prediction", "replication"):
        study = _prediction(stream, boundaries, periods, args.threads, replicate=replicate)
    elif args.study == "rerank":
        from .article_rerank import run_rerank

        study = run_rerank(stream, boundaries, evaluation)
    elif args.study in ("queue", "queue-budgets"):
        from .loader_queue import run_queue

        if args.study == "queue":
            study = run_queue(stream, boundaries, evaluation)
        else:
            study = {str(k): run_queue(stream, boundaries, evaluation, capacity=k) for k in (1792, 1536)}
    else:
        from .article_gate import run_gate

        study = run_gate(stream, boundaries, evaluation)
    output = json.dumps({"dataset": meta, "study": study}, ensure_ascii=False, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output + "\n", encoding="utf-8")
    LOG.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
