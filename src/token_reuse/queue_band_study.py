"""Test how many near-cutoff candidates a frozen token-reuse model can usefully rank."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits

from .article_gate import ROW_BYTES
from .article_study import BATCH_SIZE
from .cache import Record
from .data import file_sha
from .queue_model import QueueScorer
from .queue_replay import replay
from .queue_study import CAPACITY, SMALL_CAPACITY, WARM, _prepare, _write_json

LOG = logging.getLogger(__name__)
PERIODS = ((9000, 9400), (9400, 9800))
DEPTH = 4
SECONDARY_CAPACITY = 2032
MODEL_FILE = "depth4-binary.cbm"
BANDS = (("rule", 0), ("narrow32", 32), ("wide256", 256))


def run_study(artifacts: Path, receipt: Path) -> Record:
    """Replay two fixed, later periods using the model and first-shard priors in the timing receipt."""
    source = json.loads(receipt.read_text(encoding="utf-8"))
    hashes = {**source["input_sha256"], MODEL_FILE: source["model_file_sha256"][MODEL_FILE]}
    for name, expected in hashes.items():
        if file_sha(artifacts / name) != expected:
            raise ValueError(f"Artifact hash differs from the timing receipt: {name}")
    frozen = json.loads((artifacts / "frozen.json").read_text(encoding="utf-8"))[str(DEPTH)]
    if frozen["binary_alpha"] != 1.0 or frozen["rule"] != {"half_life": 4, "prior_weight": 128, "article_gate": True}:
        raise ValueError("Expected the original frozen depth-four binary policy")
    stream = np.load(artifacts / "fresh_tokens.npy", mmap_mode="r", allow_pickle=False)
    bounds = np.load(artifacts / "fresh_boundaries.npy", allow_pickle=False)
    starts = {start for start, _ in PERIODS}
    trace = _prepare(stream, bounds, starts, PERIODS[-1][1] + DEPTH)
    for name, target in (("prior.npy", trace.prior), ("common.npy", trace.common)):
        values = np.load(artifacts / name, allow_pickle=False)
        size = min(len(values), len(target))
        target.fill(0)
        target[:size] = values[:size]
    classifier = CatBoostClassifier()
    classifier.load_model(str(artifacts / MODEL_FILE))
    score = QueueScorer(classifier)
    capacities = (CAPACITY, SECONDARY_CAPACITY, SMALL_CAPACITY)
    arms = [(capacity, name, band) for capacity in capacities for name, band in BANDS]
    periods: list[Record] = []
    # Reverse execution order on the second period. Timing is descriptive, while traffic is deterministic.
    with threadpool_limits(limits=1):
        for i, (start, stop) in enumerate(PERIODS):
            results: Record = {str(capacity): {} for capacity in capacities}
            for capacity, name, band in reversed(arms) if i else iter(arms):
                LOG.info("Replaying [%d, %d) with capacity %d and %s", start, stop, capacity, name)
                results[str(capacity)][name] = replay(
                    trace,
                    start,
                    stop,
                    depth=DEPTH,
                    capacity=capacity,
                    warmup=WARM,
                    band=band or 32,
                    scorer=score if band else None,
                    alpha=float(bool(band)),
                    **frozen["rule"],
                )
            control = results[str(CAPACITY)]["rule"]["traffic_bytes"]
            periods.append(
                {
                    "range_half_open": [start, stop],
                    "arms": results,
                    "wide_traffic_minus_rule2048_bytes": {
                        str(k): results[str(k)]["wide256"]["traffic_bytes"] - control for k in capacities
                    },
                }
            )
    passed = {
        str(k): all(p["wide_traffic_minus_rule2048_bytes"][str(k)] <= 0 for p in periods)
        for k in (SMALL_CAPACITY, SECONDARY_CAPACITY)
    }
    return {
        "experiment": "Frozen binary CatBoost reranking beyond a known four-batch queue",
        "target": "Return during the 16 batches after the visible queue",
        "threshold": "Traffic <= the 2048-row queue rule separately on both periods",
        "primary_capacity_rows": SMALL_CAPACITY,
        "secondary_capacity_rows": SECONDARY_CAPACITY,
        "passing_both_periods": passed,
        "training_band_each_side": 32,
        "test_bands_each_side": [32, 256],
        "distribution_shift": "The wider band includes ranks outside the binary model's training band.",
        "alpha": 1.0,
        "queue_depth": DEPTH,
        "warmup_batches_per_period": WARM,
        "batch_tokens": BATCH_SIZE,
        "complete_batches_available": len(stream) // BATCH_SIZE,
        "row_bytes_two_fp32_moments": ROW_BYTES,
        "predict_threads": 1,
        "rule": frozen["rule"],
        "input_sha256": hashes,
        "corpus": {k: source[k] for k in ("first_shard_sha256", "second_shard_sha256", "tokenizer_sha256")},
        "periods": periods,
    }


def main() -> None:
    """Run the fixed comparison against previously frozen queue-timing artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/queue-timing"))
    parser.add_argument("--receipt", type=Path, default=Path("reports/queue-timing.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/queue-band.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    _write_json(args.output, run_study(args.artifacts, args.receipt))


if __name__ == "__main__":
    main()
