"""Compare predictions of the next access time with binary reuse on a bounded queue."""

from __future__ import annotations

import argparse
import hashlib
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .article_gate import _Trace
from .article_study import BATCH_SIZE, _stream
from .cache import Record
from .data import TOKENIZER_SHA, TOKENIZER_URL, asset, file_sha, read_rows
from .documents import encode_document_rows
from .queue_model import CandidateSet, fit_model
from .queue_oracle import band_oracle
from .queue_replay import FEATURES, Scorer, replay
from .queue_study import (
    CAPACITY,
    SECOND_SHA,
    SECOND_URL,
    SMALL_CAPACITY,
    WARM,
    Rule,
    _prepare,
    _write_json,
    transfer_prior,
)
from .queue_timing import FAMILIES, fit_timing
from .queue_timing_metrics import timing_metrics

LOG = logging.getLogger(__name__)
RULE = Rule(4, 128, True)
WEIGHTS = (0.0, 0.25, 0.5, 1.0)
PERIODS = {"A": (6000, 7500), "B": (7500, 9000)}
PREVIOUS_TOKEN_COUNT = 5_836_188
PREVIOUS_PREFIX_SHA = "15cbb5fe3f588ef4df9e9d0962898ba1e4c72f0564aad9dc6de986a523f70c8d"


def train_scores(trace: _Trace, depth: int, artifacts: Path) -> tuple[dict[str, Scorer], Record]:
    """Fit all objectives to the same teacher decisions and select timing on early traffic."""
    opts = {"depth": depth, "capacity": CAPACITY, **asdict(RULE)}
    samples = CandidateSet(depth, 6500)
    replay(trace, 3500, 6500 - depth, observer=samples.observe, **opts)
    binary, binary_stats = fit_model(samples, trace)
    binary.model.save_model(str(artifacts / f"depth{depth}-binary.cbm"))
    scorers: dict[str, Scorer] = {"binary": binary}
    training = {"binary": binary_stats}
    for name in FAMILIES:
        LOG.info("Fitting %s at L=%d", name, depth)
        model, stats = fit_timing(samples, trace, name, artifacts / f"depth{depth}-{name}.cbm")
        scorers[name], training[name] = model, stats
    tune = (6600, 8100 - depth)
    fallback_bytes = replay(trace, *tune, **opts)["traffic_bytes"]
    grid = []
    for family in FAMILIES:
        for weight in WEIGHTS:
            traffic = fallback_bytes
            if weight:
                traffic = replay(trace, *tune, **opts, scorer=scorers[family], alpha=weight)["traffic_bytes"]
            grid.append({"family": family, "alpha": weight, "traffic_bytes": traffic})
    selected = min(grid, key=lambda row: (row["traffic_bytes"], row["alpha"], FAMILIES.index(row["family"])))
    return scorers, {
        "rule": asdict(RULE),
        "binary_alpha": 1.0,
        "timing_family": selected["family"],
        "timing_alpha": selected["alpha"],
        "weight_grid": grid,
        "training": training,
    }


def evaluate(trace: _Trace, period: tuple[int, int], depth: int, scorers: dict[str, Scorer], frozen: Record) -> Record:
    """Measure policy-specific decisions and isolated ordering quality on a shared risk set."""
    start, stop = period
    opts = {"depth": depth, **asdict(RULE)}
    cache = {}
    for capacity in (CAPACITY, SMALL_CAPACITY):
        rule = replay(trace, start, stop, capacity=capacity, **opts)
        binary = replay(
            trace, start, stop, capacity=capacity, **opts, scorer=scorers["binary"], alpha=frozen["binary_alpha"]
        )
        weight = frozen["timing_alpha"]
        timing = (
            replay(trace, start, stop, capacity=capacity, **opts, scorer=scorers[frozen["timing_family"]], alpha=weight)
            if weight
            else rule
        )
        cache[str(capacity)] = {"control": rule, "binary": binary, "timing": timing}
    samples = CandidateSet(depth, stop)

    def diagnostic_sample(step: int, ids: np.ndarray, x: np.ndarray) -> None:
        if step >= start + WARM:
            samples.observe(step, ids, x)

    replay(trace, start, stop, capacity=CAPACITY, observer=diagnostic_sample, **opts)
    x, lag, sizes = samples.timing_rows(trace)
    scores = {name: scorer(x) if len(lag) else np.empty(0) for name, scorer in scorers.items()}
    scores["control"] = x[:, FEATURES.index("gate_score")] if len(lag) else np.empty(0)
    diagnostic = {name: timing_metrics(lag, sizes, values) for name, values in scores.items()}
    # The squared-error target is the capped waiting time including all complete non-return windows.
    counts = frozen["training"]["rmse"]["delay_histogram"]
    train_mean = float(np.average(np.arange(1, len(counts) + 1), weights=counts))
    rmse = {
        "model": float(np.sqrt(np.mean((lag + scores["rmse"]) ** 2))) if len(lag) else None,
        "training_mean_control": float(np.sqrt(np.mean((lag - train_mean) ** 2))) if len(lag) else None,
    }
    return {
        "cache": cache,
        "raw_score_diagnostics": diagnostic,
        "clipped_delay_rmse": rmse,
        "offline_return_flag_reference": band_oracle(
            trace, start, stop, depth=depth, capacity=CAPACITY, rule=asdict(RULE), return_flag_only=True
        ),
        "offline_band_reference": band_oracle(trace, start, stop, depth=depth, capacity=CAPACITY, rule=asdict(RULE)),
    }


def run_study(artifacts: Path, first: Path | None, second: Path | None, tokenizer: Path | None) -> Record:
    """Freeze first-shard fits and then replay two new contiguous periods on the second shard."""
    tokens, bounds, _, source = _stream(first, tokenizer)
    train = _prepare(tokens, bounds, {3500, 6600}, 8100)
    artifacts.mkdir(parents=True, exist_ok=True)
    models, frozen = {}, {}
    for depth in (4, 16):
        models[depth], frozen[str(depth)] = train_scores(train, depth, artifacts)
    _write_json(artifacts / "frozen.json", frozen)
    np.save(artifacts / "prior.npy", train.prior)
    np.save(artifacts / "common.npy", train.common)
    cache = Path.home() / ".cache" / "wikitext-token-reuse"
    shard = second or asset(cache, "train-second.parquet", SECOND_URL, SECOND_SHA)
    if file_sha(shard) != SECOND_SHA:
        raise ValueError("Expected the registered second WikiText training shard")
    tok = tokenizer or asset(cache, "qwen2-tokenizer.json", TOKENIZER_URL, TOKENIZER_SHA)
    rows, _ = read_rows([shard], 95_000)
    stream, starts = encode_document_rows(rows, tok, chunk_breaks=(55_000, 80_000))
    if hashlib.sha256(memoryview(stream[:PREVIOUS_TOKEN_COUNT])).hexdigest() != PREVIOUS_PREFIX_SHA:
        raise ValueError("The previous second-shard token prefix changed")
    np.save(artifacts / "fresh_tokens.npy", stream)
    np.save(artifacts / "fresh_boundaries.npy", starts)
    fresh = transfer_prior(
        train, _prepare(stream, starts, {p[0] for p in PERIODS.values()}, max(p[1] for p in PERIODS.values()) + 32)
    )
    periods: Record = {}
    for name, period in PERIODS.items():
        periods[name] = {}
        for depth, scorers in models.items():
            LOG.info("Evaluating period %s at L=%d", name, depth)
            periods[name][str(depth)] = evaluate(fresh, period, depth, scorers, frozen[str(depth)])
    return {
        "first_shard_sha256": source["training_source_sha256"],
        "second_shard_sha256": SECOND_SHA,
        "tokenizer_sha256": TOKENIZER_SHA,
        "second_nonblank_rows": len(rows),
        "second_tokens": len(stream),
        "second_complete_batches": len(stream) // BATCH_SIZE,
        "periods_half_open": PERIODS,
        "warmup_batches": WARM,
        "features": FEATURES,
        "calibration": frozen,
        "periods": periods,
        "input_sha256": {
            name: file_sha(artifacts / name)
            for name in ("fresh_tokens.npy", "fresh_boundaries.npy", "prior.npy", "common.npy", "frozen.json")
        },
        "model_file_sha256": {
            f"depth{d}-{n}.cbm": file_sha(artifacts / f"depth{d}-{n}.cbm") for d in models for n in models[d]
        },
    }


def main() -> None:
    """Run the timing-objective study and save aggregate evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--second-parquet", type=Path)
    parser.add_argument("--tokenizer-json", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/queue-timing"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/queue-timing/measurements.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    _write_json(args.output, run_study(args.artifacts, args.parquet, args.second_parquet, args.tokenizer_json))


if __name__ == "__main__":
    main()
