"""Test a preregistered small-cache transfer on disjoint episodes of WikiText's second shard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from catboost import CatBoostClassifier

from .cache import Array, Record
from .continuation import evaluation_rows
from .data import FEATURES, file_sha
from .host_tier import ROW_BYTES, Trace, load, replay
from .queue_study import _write_json

STARTS = (5500, 7500)
LENGTH = 1000
QUEUE = 4
WARM = 200
ARMS = (("frequency", 4096), ("lfu", 4096), ("cat6", 4096), ("cat6", 4032), ("cat6", 3968))


def episode(stream: Array, start: int, model: CatBoostClassifier) -> tuple[Trace, Array]:
    """Build aligned feature and score arrays from the shard prefix and episode, including its queue tail."""
    rows = evaluation_rows(stream, start, start + LENGTH + QUEUE)
    x = rows["x"]
    probabilities = np.asarray(model.predict_proba(np.asfortranarray(x), thread_count=1)[:, 1])
    return Trace.from_arrays(rows["batch"], rows["token"], probabilities, x[:, 3], rows["known_before"]), x


def study(data: Path, models: Path, tokens: Path, timing: Path, benchmark: Path, plans: Path | None = None) -> Record:
    """Compare frozen first-shard scores and controls under an equal physical row/traffic protocol."""
    timing_record = json.loads(timing.read_text())
    original = json.loads(benchmark.read_text())
    token_sha = file_sha(tokens)
    if token_sha != timing_record["input_sha256"]["fresh_tokens.npy"]:
        raise ValueError("Second-shard token asset differs from the published receipt")
    source_trace, metadata = load(data, models)
    hashes = metadata["input_sha256"]
    if (
        hashes["cat6_scores.npy"] != original["models"]["cat6"]["score_sha256"]
        or hashes["data_manifest"] != original["dataset"]["manifest_sha256"]
    ):
        raise ValueError("First-shard scores or data differ from the original benchmark")
    model_path = models / "cat6.cbm"
    model = CatBoostClassifier()
    model.load_model(str(model_path))
    first_x = np.load(data / "valid_x.npy", allow_pickle=False, mmap_mode="r")
    first_predictions = model.predict_proba(np.asfortranarray(first_x), thread_count=1)[:, 1]
    if not np.array_equal(first_predictions, source_trace.prob):
        raise ValueError("Saved model does not reproduce original late-test scores")
    stream = np.load(tokens, allow_pickle=False, mmap_mode="r")
    periods: dict[str, Record] = {}
    for start in STARTS:
        stop = start + LENGTH
        trace, _ = episode(stream, start, model)
        runs = {}
        for policy, capacity in ARMS:
            name = f"{policy}-k{capacity}"
            runs[name], events = replay(trace, capacity, policy, warm=WARM, depth=QUEUE)
            if plans is not None:
                directory = plans / str(start)
                directory.mkdir(exist_ok=True, parents=True)
                with NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as handle:
                    temporary = Path(handle.name)
                try:
                    np.savez(temporary, allow_pickle=False, **events)
                    temporary.replace(directory / f"{name}.npz")
                finally:
                    temporary.unlink(missing_ok=True)
        best = min(("frequency-k4096", "lfu-k4096"), key=lambda name: runs[name]["traffic_bytes"])
        budget = runs[best]["traffic_bytes"]
        periods[str(start)] = {
            "episode_half_open": [start, stop],
            "measured_half_open": [start + WARM, stop],
            "already_materialized_at_start": int(trace.known.sum()),
            "stronger_control": best,
            "control_traffic_bytes": budget,
            "arms": runs,
            "cat6_delta_vs_best_control_bytes": {
                str(capacity): runs[f"cat6-k{capacity}"]["traffic_bytes"] - budget for capacity in (4096, 4032, 3968)
            },
        }
    return {
        "scope": "Replayed host RAM cache of full rows with a four-batch visible queue; SSD bytes are simulated.",
        "decision_timing": "Frozen original return-within-100 scores from current features; cache decisions access "
        "only observed requests and four visible future ID sets. Labels are unused.",
        "episodes": periods,
        "queue_batches": QUEUE,
        "warm_batches": WARM,
        "row_bytes": ROW_BYTES,
        "features": list(FEATURES),
        "small_budget_rows": 4032,
        "saved_resident_bytes": (4096 - 4032) * ROW_BYTES,
        "primary_criterion": "At 4032 rows, Cat6's total bytes <= the better of frequency+recency and LFU "
        "at 4096 in each measured interval.",
        "primary_passed_both": all(p["cat6_delta_vs_best_control_bytes"]["4032"] <= 0 for p in periods.values()),
        "input_sha256": {
            "second_shard_tokens": token_sha,
            "second_parquet": timing_record["second_shard_sha256"],
            "benchmark_report": file_sha(benchmark),
            "timing_report": file_sha(timing),
            "first_shard_data_manifest": hashes["data_manifest"],
            "verified_original_cat6_scores": hashes["cat6_scores.npy"],
            "frozen_cat6": file_sha(model_path),
        },
        "first_shard_verified_predictions": len(first_predictions),
    }


def main() -> None:
    """Run the second-shard test from the frozen original model and verified token asset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--tokens", type=Path, default=Path("artifacts/queue-timing/fresh_tokens.npy"))
    parser.add_argument("--timing", type=Path, default=Path("reports/queue-timing.json"))
    parser.add_argument("--benchmark", type=Path, default=Path("reports/benchmark.json"))
    parser.add_argument("--plans", type=Path, help="Optional directory for hardware-ready episode plans.")
    parser.add_argument("--output", type=Path, default=Path("reports/host-tier-transfer.json"))
    args = parser.parse_args()
    _write_json(args.output, study(args.data, args.models, args.tokens, args.timing, args.benchmark, args.plans))


if __name__ == "__main__":
    main()
