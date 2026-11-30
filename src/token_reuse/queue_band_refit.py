"""Train a residual-return CatBoost on the same wide admission band it will rerank."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from .cache import Record
from .data import PARQUET_SHA, TOKEN_PARTS, TOKENIZER_SHA, file_sha, read_rows
from .documents import encode_document_rows
from .queue_model import CandidateSet, QueueScorer
from .queue_replay import FEATURES, replay
from .queue_study import WARM, _prepare, _write_json, transfer_prior
from .queue_timing_study import RULE

LOG = logging.getLogger(__name__)
PERIODS = {"A": (9000, 9400), "B": (9400, 9800)}
DEPTH = 4
BAND = 256
CAPACITIES = (2048, 1984, 2032)


def run_study(source: Path, archived_inputs: Path, baseline_path: Path, model_path: Path) -> Record:
    """Fit on first-shard teacher decisions and replay the frozen policy on two disjoint test windows."""
    baseline = json.loads(baseline_path.read_text())
    parquet = source / "train.parquet"
    tokenizer = source / "qwen2-tokenizer.json"
    if file_sha(parquet) != PARQUET_SHA or file_sha(tokenizer) != TOKENIZER_SHA:
        raise ValueError("First shard or tokenizer does not match the original coursework")
    LOG.info("Encoding the registered 80,000-row first-shard prefix")
    rows, _ = read_rows([parquet], 80_000)
    stream, bounds = encode_document_rows(rows, tokenizer)
    del rows
    count, checksum = TOKEN_PARTS["fit"]
    if len(stream) != count or hashlib.sha256(memoryview(stream)).hexdigest() != checksum:
        raise ValueError("First-shard tokenization differs from the published prefix")
    trace = _prepare(stream, bounds, {3500}, 6500)
    del stream, bounds
    options = {"depth": DEPTH, "band": BAND, **asdict(RULE)}
    samples = CandidateSet(DEPTH, 6500)
    replay(trace, 3500, 6500 - DEPTH, observer=samples.observe, capacity=2048, **options)
    x, y = samples.labeled_rows(trace)
    config = {**baseline["calibration"][str(DEPTH)]["training"]["binary"]["config"], "thread_count": 4}
    if not y.size or not y.any() or y.all():
        raise ValueError("Expected both target classes among the purged candidates")
    LOG.info("Training on %d teacher candidate rows", len(y))
    training = samples.summary(y)
    del samples
    before = perf_counter()
    model = CatBoostClassifier(**config)
    model.fit(x, y)
    fit_seconds = perf_counter() - before
    del x, y
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    scorer = QueueScorer(model)

    files = {name: archived_inputs / name for name in ("fresh_tokens.npy", "fresh_boundaries.npy")}
    hashes = {name: file_sha(path) for name, path in files.items()}
    if any(hashes[k] != baseline["input_sha256"][k] for k in files):
        raise ValueError("Second-shard inputs differ from the archived trace")
    test = transfer_prior(
        trace,
        _prepare(
            np.load(files["fresh_tokens.npy"], mmap_mode="r"),
            np.load(files["fresh_boundaries.npy"], mmap_mode="r"),
            {start for start, _ in PERIODS.values()},
            max(stop for _, stop in PERIODS.values()) + DEPTH,
        ),
    )
    del trace
    measured = {
        name: {
            str(k): replay(test, start, stop, capacity=k, scorer=scorer, alpha=1.0, warmup=WARM, **options)
            for k in CAPACITIES
        }
        for name, (start, stop) in PERIODS.items()
    }
    return {
        "hypothesis": "Including the full deployment band in teacher training improves traffic on new windows.",
        "teacher": {**options, "capacity": 2048, "start": 3500, "target_stop_exclusive": 6500},
        "features": FEATURES,
        "training": {**training, "config": config, "fit_seconds": fit_seconds},
        "deployment": {**options, "alpha": 1.0, "capacities": CAPACITIES, "warmup_batches": WARM},
        "periods_half_open": PERIODS,
        "first_shard_sha256": PARQUET_SHA,
        "first_shard_80000_row_tokens_sha256": checksum,
        "tokenizer_sha256": TOKENIZER_SHA,
        "model_file_sha256": file_sha(model_path),
        "control_report_sha256": file_sha(baseline_path),
        "second_shard_input_sha256": hashes,
        "periods": measured,
    }


def main() -> None:
    """Run the fixed wide-band fit and save the aggregate traffic receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument("--archived-inputs", type=Path, default=Path("artifacts/queue-timing"))
    parser.add_argument("--baseline", type=Path, default=Path("reports/queue-timing.json"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/queue-band-refit/wide.cbm"))
    parser.add_argument("--output", type=Path, default=Path("reports/queue-band-refit.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    result = run_study(args.source_cache, args.archived_inputs, args.baseline, args.model)
    _write_json(args.output, result)


if __name__ == "__main__":
    main()
