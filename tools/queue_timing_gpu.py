"""Compare binary and next-use timing scores in live Muon training steps."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from catboost import CatBoostClassifier
from queue_gpu_check import QUEUE, _inputs, _metadata, _run, _setup_cuda

from token_reuse.cache import Record
from token_reuse.data import file_sha
from token_reuse.queue_model import QueueScorer
from token_reuse.queue_replay import Scorer

STARTS = (6000, 7500)
ORDERS = (("control", "binary", "timing"), ("binary", "control", "timing"))
LOG = logging.getLogger(__name__)


def benchmark(artifacts: Path) -> Record:
    """Apply the frozen policies on identical episodes, reversing each order on the second repeat."""
    from token_reuse import queue_timing

    _setup_cuda()
    frozen = json.loads((artifacts / "frozen.json").read_text(encoding="utf-8"))[str(QUEUE)]
    rule = frozen["rule"]
    if set(rule) != {"half_life", "prior_weight", "article_gate"}:
        raise ValueError("Unexpected keys in the frozen fallback rule")
    family = frozen["timing_family"]
    if family not in ("rmse", "pairlogit"):
        raise ValueError("Unknown frozen timing model")
    binary_alpha = float(frozen["binary_alpha"])
    timing_alpha = float(frozen["timing_alpha"])
    if not (0 <= binary_alpha <= 1 and 0 <= timing_alpha <= 1):
        raise ValueError("Invalid frozen blending coefficients")

    binary_path = f"depth{QUEUE}-binary.cbm"
    timing_path = f"depth{QUEUE}-{family}.cbm"
    batches, trace, inputs = _inputs(artifacts, STARTS, (binary_path, timing_path))
    classifier = CatBoostClassifier()
    classifier.load_model(str(artifacts / binary_path))
    policies: dict[str, tuple[float, Scorer | None]] = {
        "control": (0.0, None),
        "binary": (binary_alpha, QueueScorer(classifier)),
        "timing": (timing_alpha, queue_timing.TimingScorer.load(family, artifacts / timing_path)),
    }
    numerical_keys = ("train_nll", "eval_nll", "state_sha256")
    placement_keys = ("hits", "requests", "misses", "measured_bytes", "scored_candidate_rows")
    runs = []
    for start, first_order in zip(STARTS, ORDERS, strict=True):
        reference: Record = {}
        first_arms: dict[str, Record] = {}
        for repeat, order in enumerate((first_order, first_order[::-1]), start=1):
            arms: dict[str, Record] = {}
            for name in order:
                LOG.info("GPU episode %d repeat %d policy %s", start, repeat, name)
                alpha, scorer = policies[name]
                arms[name] = _run(trace, batches, start, rule, alpha, scorer)
            if repeat == 1:
                reference = arms["control"]
                first_arms = arms
            matches = {k: all(row[k] == reference[k] for row in arms.values()) for k in numerical_keys}
            if not all(matches.values()):
                raise AssertionError(f"Numerical trajectories differ at {start}, repeat {repeat}: {matches}")
            for name, row in arms.items():
                if any(row[k] != first_arms[name][k] for k in placement_keys):
                    raise AssertionError(f"Placement changed across repeats for {name} at {start}")
                if row["alpha"] == 0 and any(row[k] != arms["control"][k] for k in placement_keys):
                    raise AssertionError(f"Zero-weight policy differs from control: {name}")
            runs.append({"start": start, "repeat": repeat, "order": list(order), "exact_equal": matches, "arms": arms})
    result = _metadata(inputs, rule)
    result["source_sha256"].update(
        {
            "queue_timing_gpu.py": file_sha(Path(__file__)),
            "queue_timing.py": file_sha(Path(queue_timing.__file__)),
        }
    )
    result.update(
        timing_family=family,
        alpha={"control": 0.0, "binary": binary_alpha, "timing": timing_alpha},
        repeat_counters_equal=True,
        runs=runs,
    )
    return result


def main() -> None:
    """Run and save the hardware timing-objective comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/queue-timing"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(2)
    result = benchmark(args.artifacts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
