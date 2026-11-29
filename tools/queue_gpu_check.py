"""Measure live queue policies in the reference host-embedding Muon training loop."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import logging
import os
from collections.abc import Generator
from pathlib import Path

import numpy as np
import torch
from catboost import CatBoostClassifier
from catboost import __version__ as catboost_version
from queue_reference import ORIGINAL_SHA256, row_cache, trainer
from queue_reference import model as reference_model

from token_reuse.article_gate import _prepare, _Trace
from token_reuse.cache import Array, Record
from token_reuse.data import file_sha
from token_reuse.queue_model import QueueScorer
from token_reuse.queue_replay import Scorer, retention_steps

STARTS = (2000, 3500)
BATCH_SIZE = 1024
STEPS, WARMUP, EVAL = 64, 24, 4
CAPACITY, QUEUE = 2048, 4
DEPTH, WIDTH, HEADS = 4, 256, 8
LOG = logging.getLogger(__name__)


class LivePolicy:
    """Advance the policy once per trainer step on the corresponding batch."""

    def __init__(self, trace: _Trace, start: int, steps: Generator[Array, None, Record]) -> None:
        self.trace = trace
        self.index = start
        self.steps = steps

    def step(self, ids: Array, counts: Array) -> Array:
        """Check trace alignment and choose rows before the live optimizer update."""
        if not np.array_equal(ids, self.trace.rows[self.index].ids) or int(counts.sum()) != BATCH_SIZE:
            raise ValueError("Trainer batch does not match the retention trace")
        self.index += 1
        return next(self.steps)

    def finish(self) -> Record:
        """Read final counters and reject a policy that did not consume the whole episode."""
        try:
            next(self.steps)
        except StopIteration as end:
            return end.value
        raise ValueError("The trainer returned before the end of the policy episode")


def _inputs(
    folder: Path, starts: tuple[int, ...] = STARTS, checkpoints: tuple[str, ...] = ("depth4.cbm",)
) -> tuple[Array, _Trace, dict[str, str]]:
    """Prepare history on the held-out shard and load the frozen first-shard priors."""
    names = ("fresh_tokens.npy", "fresh_boundaries.npy", "prior.npy", "common.npy", "frozen.json", *checkpoints)
    hashes = {name: file_sha(folder / name) for name in names}
    stream = np.load(folder / names[0], mmap_mode="r", allow_pickle=False)
    if stream.ndim == 2 and stream.shape[1] == BATCH_SIZE:
        stream = stream.reshape(-1)
    if stream.ndim != 1 or stream.dtype.kind not in "iu":
        raise ValueError("Expected a flat integer token stream or 1024-token batches")
    stop = max(starts) + STEPS + max(EVAL, QUEUE)
    if stream.size < stop * BATCH_SIZE:
        raise ValueError("The held-out shard must include all fixed episodes, labels and visible queues")
    boundaries = np.load(folder / names[1], allow_pickle=False)
    if boundaries.ndim != 1 or boundaries.dtype.kind not in "iu":
        raise ValueError("Expected integer heading offsets")
    if boundaries.size and (boundaries[0] < 0 or np.any(np.diff(boundaries.astype(np.int64)) <= 0)):
        raise ValueError("Expected ascending heading offsets")
    if not boundaries.size or boundaries[0] != 0:
        boundaries = np.r_[0, boundaries]
    # A positive dummy prefix only allocates the arrays. Replace both priors below.
    trace = _prepare(stream, boundaries, BATCH_SIZE, 1, set(starts), stop)
    for name, target in (("prior.npy", trace.prior), ("common.npy", trace.common)):
        values = np.load(folder / name, allow_pickle=False)
        if values.ndim != 1 or not values.size or not np.all(np.isfinite(values)):
            raise ValueError(f"Invalid first-shard values in {name}")
        target.fill(0)
        seen = min(len(target), len(values))
        target[:seen] = values[:seen]
    return stream[: stop * BATCH_SIZE].reshape(stop, BATCH_SIZE), trace, hashes


def _run(trace: _Trace, batches: Array, start: int, rule: Record, alpha: float, scorer: Scorer | None) -> Record:
    """Measure one seeded training episode and verify GPU hits against the live controller."""
    stop = start + STEPS
    device = torch.device("cuda", 0)
    steps = retention_steps(
        trace,
        start,
        stop,
        depth=QUEUE,
        capacity=CAPACITY,
        alpha=alpha,
        scorer=scorer if alpha else None,
        warmup=WARMUP,
        **rule,
    )
    live = LivePolicy(trace, start, steps)
    geometry = trainer.Geometry(width=WIDTH, heads=HEADS)
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    row = trainer.train(
        live,
        batches[start:stop],
        batches[stop : stop + EVAL],
        g=geometry,
        depth=DEPTH,
        k=CAPACITY,
        warm=WARMUP,
        device=device,
    )
    replay = live.finish()
    if live.index != stop or any(row[name] != replay[name] for name in ("hits", "requests", "misses")):
        raise AssertionError("Host placement and live decision stream disagree")
    measured = row["measured_bytes"]
    row.update(
        alpha=alpha,
        mean_step_ms=float(np.mean(row["step_ms"])),
        median_policy_ms=float(np.median(row["policy_ms"])),
        h2d_bytes=sum(v for k, v in measured.items() if k.endswith("_h2d")),
        d2h_bytes=sum(v for k, v in measured.items() if k.endswith("_d2h")),
        scored_candidate_rows=replay["scored_candidate_rows"],
    )
    if row["h2d_bytes"] + row["d2h_bytes"] != sum(measured.values()):
        raise ValueError("Unrecognized transfer direction in reference trainer")
    return row


def _setup_cuda() -> None:
    """Use deterministic kernels and check compatibility before comparison."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available() or not hasattr(torch.optim, "Muon"):
        raise RuntimeError("Requires CUDA and torch.optim.Muon")


def _metadata(inputs: dict[str, str], rule: Record) -> Record:
    """Describe the common hardware, reference trainer, and scope of the measured steps."""
    sources = {
        Path(module.__file__ or "").name: file_sha(Path(module.__file__ or ""))
        for module in (trainer, reference_model, row_cache)
    }
    return {
        "hardware": {
            "torch": str(torch.__version__),
            "catboost": catboost_version,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "total_vram_bytes": torch.cuda.get_device_properties(0).total_memory,
        },
        "source_sha256": {
            **sources,
            "queue_gpu_check.py": file_sha(Path(__file__)),
            "queue_replay.py": file_sha(Path(importlib.import_module("token_reuse.queue_replay").__file__ or "")),
        },
        "reference_origin_sha256": ORIGINAL_SHA256,
        "input_sha256": inputs,
        "seed": trainer.SEED,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "batch_tokens": BATCH_SIZE,
        "architecture": {
            "vocab": reference_model.VOCAB,
            "width": WIDTH,
            "depth": DEPTH,
            "heads": HEADS,
            "context": trainer.Geometry().context,
            "parameter_dtype": "float32",
        },
        "steps": STEPS,
        "warmup_steps": WARMUP,
        "evaluation_steps": EVAL,
        "capacity": CAPACITY,
        "queue_depth": QUEUE,
        "frozen_rule": rule,
        "timing_scope": "Synchronized full training steps including current batch deduplication and live placement; "
        "future unique IDs and heading positions were prepared on CPU. Excludes artifact preparation, "
        "final cache flush and evaluation. No transfer overlap was introduced.",
        "traffic_scope": "Measured FP32 input weight and two AdamW moments, actual payload copied to/from CUDA. "
        "The hardware optimizer starts each episode from fresh model and optimizer weights.",
    }


def benchmark(artifacts: Path) -> Record:
    """Run the registered AB/BA pair and capture evidence for transfer and numerical equality."""
    _setup_cuda()
    batches, trace, inputs = _inputs(artifacts)
    frozen = json.loads((artifacts / "frozen.json").read_text(encoding="utf-8"))[str(QUEUE)]
    rule = frozen["rule"]
    if set(rule) != {"half_life", "prior_weight", "article_gate"}:
        raise ValueError("Unexpected keys in the frozen fallback rule")
    alpha = float(frozen["alpha"])
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid frozen blending coefficient")
    model = CatBoostClassifier()
    model.load_model(str(artifacts / "depth4.cbm"))
    scorer = QueueScorer(model)
    alternative = "hybrid" if alpha else "diagnostic_alpha1"
    policies = {"control": 0.0, alternative: alpha if alpha else 1.0}
    pairs = []
    for index, start in enumerate(STARTS):
        order = list(policies)
        if index % 2:
            order.reverse()
        arms = {}
        for name in order:
            LOG.info("Running %s at batch %d", name, start)
            arms[name] = _run(trace, batches, start, rule, policies[name], scorer)
        left, right = arms["control"], arms[alternative]
        matches = {k: left[k] == right[k] for k in ("train_nll", "eval_nll", "state_sha256")}
        if not all(matches.values()):
            raise AssertionError(f"Numerical trajectories differ at batch {start}: {matches}")
        pairs.append({"start": start, "order": order, "exact_equal": matches, "arms": arms})
    return {**_metadata(inputs, rule), "frozen_alpha": alpha, "tested_alternative": alternative, "pairs": pairs}


def main() -> None:
    """Run the GPU training benchmark on locally generated, frozen experiment artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/queue-hybrid"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(2)
    result = benchmark(args.artifacts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
