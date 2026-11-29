"""Measure the incremental value of ML beyond an exact, finite loader queue."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import article_gate as gate
from .article_study import BATCH_SIZE, _stream
from .cache import Array, Record
from .data import PARQUET_URL, TOKENIZER_SHA, TOKENIZER_URL, asset, file_sha, read_rows
from .documents import encode_document_rows
from .queue_model import CandidateSet, QueueScorer, diagnose_model, fit_model
from .queue_oracle import band_oracle
from .queue_replay import FEATURES, replay

LOG = logging.getLogger(__name__)
SECOND_SHA = "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720"
SECOND_URL = PARQUET_URL.replace("train-00000-of-", "train-00001-of-")
PRIOR_STOP = 2000
CAPACITY = 2048
SMALL_CAPACITY = 1984
WARM = 100
FRESH_PERIODS = {"fresh_a": (2000, 3500), "fresh_b": (3500, 5000)}


@dataclass(frozen=True)
class Rule:
    """Parameters for the causally updated baseline retention score."""

    half_life: float
    prior_weight: float
    article_gate: bool


RULES = (Rule(2, 8, True), Rule(4, 128, False), Rule(4, 128, True), Rule(4, 32, True))


def transfer_prior(source: gate._Trace, target: gate._Trace) -> gate._Trace:
    """Keep test-shard history local and transfer only early training-shard statistics."""
    prior = np.zeros_like(target.prior)
    common = np.zeros_like(target.common)
    overlap = min(len(prior), len(source.prior))
    prior[:overlap] = source.prior[:overlap]
    common[:overlap] = source.common[:overlap]
    return replace(target, prior=prior, common=common, fit_documents=source.fit_documents)


def _prepare(tokens: Array, bounds: Array, starts: set[int], stop: int) -> gate._Trace:
    """Build per-batch traces and prefix snapshots for the fixed episodes."""
    if stop > len(tokens) // BATCH_SIZE:
        raise ValueError("Insufficient complete batches for the registered study")
    cuts = np.union1d([0], bounds)
    return gate._prepare(tokens, cuts, BATCH_SIZE, PRIOR_STOP, starts, stop)


def calibrate(trace: gate._Trace, depth: int) -> tuple[Rule, QueueScorer, float, Record]:
    """Select a simple teacher, fit the conditional learner, then select its rank weight."""
    LOG.info("Selecting control for L=%d", depth)
    rule_grid = []
    for candidate in RULES:
        trial = replay(trace, 2000, 3400 - depth, depth=depth, capacity=CAPACITY, **asdict(candidate))
        rule_grid.append({"rule": asdict(candidate), "traffic_bytes": trial["traffic_bytes"]})
    rule = RULES[min(range(len(RULES)), key=lambda i: rule_grid[i]["traffic_bytes"])]
    args = {"depth": depth, "capacity": CAPACITY, **asdict(rule)}
    samples = CandidateSet(depth, 6500)
    replay(trace, 3500, 6500 - depth, observer=samples.observe, **args)
    model, training = fit_model(samples, trace)
    grid = []
    for alpha in (0.0, 0.25, 0.5, 1.0):
        trial = replay(trace, 6600, 8100 - depth, scorer=model, alpha=alpha, **args)
        grid.append({"alpha": alpha, "traffic_bytes": trial["traffic_bytes"]})
    alpha = min(grid, key=lambda a: (a["traffic_bytes"], a["alpha"]))["alpha"]
    receipt = {"rule_grid": rule_grid, "rule": asdict(rule), "training": training, "weight_grid": grid, "alpha": alpha}
    return rule, model, alpha, receipt


def measure(
    trace: gate._Trace, period: tuple[int, int], depth: int, rule: Rule, model: QueueScorer, alpha: float
) -> Record:
    """Compare live policies, then measure residual AP on a separate fixed-teacher replay."""
    start, stop = period
    args = {"depth": depth, **asdict(rule)}
    results = {}
    for capacity in (CAPACITY, SMALL_CAPACITY):
        control = replay(trace, start, stop, capacity=capacity, **args)
        hybrid = replay(trace, start, stop, capacity=capacity, **args, alpha=alpha, scorer=model) if alpha else control
        results[str(capacity)] = {"control": control, "hybrid": hybrid}
    samples = CandidateSet(depth, stop)

    def observe(step: int, ids: Array, x: Array) -> None:
        if step >= start + WARM:
            samples.observe(step, ids, x)

    replay(trace, start, stop, capacity=CAPACITY, observer=observe, **args)
    diagnostic = diagnose_model(samples, trace, model, strong_column=FEATURES.index("gate_score"))
    oracle = band_oracle(trace, start, stop, depth=depth, capacity=CAPACITY, rule=asdict(rule))
    return {"cache": results, "residual_ap_on_matched_candidates": diagnostic, "offline_boundary_reference": oracle}


def _write_json(path: Path, record: Record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_study(parquet: Path | None, second_parquet: Path | None, tokenizer: Path | None, artifacts: Path) -> Record:
    """Fit using only the early first shard, then replay the same policies on both shards."""
    stream, boundaries, periods, source = _stream(parquet, tokenizer)
    start, stop = periods["primary"]
    train = _prepare(stream, boundaries, {2000, 3500, 6600, start}, stop + 32)
    artifacts.mkdir(parents=True, exist_ok=True)
    models = {}
    receipts = {}
    for depth in (4, 16):
        rule, model, alpha, receipt = calibrate(train, depth)
        models[depth] = rule, model, alpha
        model.model.save_model(str(artifacts / f"depth{depth}.cbm"))
        receipts[str(depth)] = receipt
    # Persist the frozen choices before reading the evaluation shard.
    _write_json(artifacts / "frozen.json", receipts)
    np.save(artifacts / "prior.npy", train.prior)
    np.save(artifacts / "common.npy", train.common)
    cache = Path.home() / ".cache" / "wikitext-token-reuse"
    second = second_parquet or asset(cache, "train-second.parquet", SECOND_URL, SECOND_SHA)
    if file_sha(second) != SECOND_SHA:
        raise ValueError("Second training shard checksum does not match the registered revision")
    tok = tokenizer or asset(cache, "qwen2-tokenizer.json", TOKENIZER_URL, TOKENIZER_SHA)
    rows, _ = read_rows([second], 55_000)
    new_tokens, new_bounds = encode_document_rows(rows, tok)
    np.save(artifacts / "fresh_tokens.npy", new_tokens)
    np.save(artifacts / "fresh_boundaries.npy", new_bounds)
    fresh = transfer_prior(train, _prepare(new_tokens, new_bounds, {2000, 3500}, 5032))
    tests = [("primary", train, (start, stop)), *((k, fresh, v) for k, v in FRESH_PERIODS.items())]
    measured: Record = {}
    for key, trace, period in tests:
        measured[key] = {}
        for depth, (rule, model, alpha) in models.items():
            LOG.info("Evaluating %s at depth %d", key, depth)
            measured[key][str(depth)] = measure(trace, period, depth, rule, model, alpha)
    return {
        "model_file_sha256": {str(depth): file_sha(artifacts / f"depth{depth}.cbm") for depth in models},
        "source": source,
        "second_shard_sha256": SECOND_SHA,
        "second_shard_rows": len(rows),
        "second_complete_batches": len(new_tokens) // BATCH_SIZE,
        "second_token_npy_sha256": file_sha(artifacts / "fresh_tokens.npy"),
        "second_boundaries_npy_sha256": file_sha(artifacts / "fresh_boundaries.npy"),
        "periods_half_open": {k: period for k, _, period in tests},
        "warmup_batches": WARM,
        "features": FEATURES,
        "calibration": receipts,
        "periods": measured,
    }


def main() -> None:
    """Run the numerical benchmark and save its aggregate receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--second-parquet", type=Path)
    parser.add_argument("--tokenizer-json", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/queue-hybrid"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/queue-hybrid/measurements.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    result = run_study(args.parquet, args.second_parquet, args.tokenizer_json, args.artifacts)
    _write_json(args.output, result)


if __name__ == "__main__":
    main()
