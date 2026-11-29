"""Replay causal, post-update cache retention for the two FP32 moments of sparse AdamW."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]
Record = dict[str, Any]
LOG = logging.getLogger(__name__)
BLOCK_BATCHES = 128


def _offsets(batches: Array, tokens: Array, known_before: Array) -> Array:
    if batches.ndim != 1 or not batches.size or batches.dtype.kind not in "iu" or batches[0] < 0:
        raise ValueError("Expected a nonempty vector of nonnegative integer batch IDs")
    if tokens.shape != batches.shape or tokens.dtype.kind not in "iu":
        raise ValueError("Expected one integer token ID per observation")
    if known_before.ndim != 1 or known_before.dtype != np.bool_:
        raise ValueError("known_before must be a boolean vocabulary mask")
    if np.any(tokens < 0) or np.any(tokens >= known_before.size):
        raise ValueError("Token ID outside the vocabulary")
    if np.any(batches[1:] < batches[:-1]) or np.any(np.diff(batches) > 1):
        raise ValueError("Expected contiguous chronological batches")
    same_batch = batches[1:] == batches[:-1]
    if np.any(same_batch & (tokens[1:] <= tokens[:-1])):
        raise ValueError("Each batch must have increasing, unique token IDs")
    return np.r_[0, np.flatnonzero(~same_batch) + 1, len(tokens)]


def _metrics(counts: Array, row_bytes: int) -> Record:
    requests, hits, cold, writes = map(int, counts.sum(axis=0))
    misses = requests - hits
    reads = misses - cold
    return {
        "requests": requests,
        "hits": hits,
        "misses": misses,
        "cold_misses": cold,
        "hit_rate": hits / requests,
        "h2d_rows": reads,
        "d2h_rows": writes,
        "h2d_bytes": reads * row_bytes,
        "d2h_bytes": writes * row_bytes,
        "traffic_bytes": (reads + writes) * row_bytes,
    }


def simulate(
    batches: Array,
    tokens: Array,
    scores: Array,
    known_before: Array,
    *,
    capacity: int = 2048,
    width: int = 896,
    warmup_batches: int = 100,
) -> Record:
    """Replay an empty GPU cache with initialized host rows given by the pre-validation mask.

    Args:
        batches: Contiguous validation batch IDs, one ID per observation.
        tokens: Increasing distinct token IDs within each batch.
        scores: Finite retention scores for the current observations in the same order.
        known_before: Tokens with host states before the validation segment begins.
        capacity: Persistent slots after an update; active rows may also need scratch space.
        width: Embedding width. Each retained row holds two FP32 optimizer moments.
        warmup_batches: Initial batches that update all state but contribute no counters.

    Returns:
        Measured hits and simulated payload bytes, including chronological blocks.
        A first-ever miss creates zero moments locally. Each dirty eviction writes both
        moments to the host. The final resident rows stay cached.
    """
    offsets = _offsets(batches, tokens, known_before)
    batch_count = len(offsets) - 1
    if capacity < 1 or width < 1 or not 0 <= warmup_batches < batch_count:
        raise ValueError("Capacity and width must be positive, and at least one batch must be measured")
    if scores.shape != tokens.shape or scores.dtype.kind not in "fiu" or not np.isfinite(scores).all():
        raise ValueError("Expected one finite numeric score per observation")

    row_bytes = 2 * width * np.dtype(np.float32).itemsize
    tokens = tokens.astype(np.intp, copy=False)
    known = known_before.copy()
    priority = np.zeros(known.size, dtype=np.float64)
    resident = np.empty(0, dtype=np.intp)
    counts = np.empty((batch_count - warmup_batches, 4), dtype=np.int64)
    for step, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        ids = tokens[start:stop]
        pool = np.union1d(resident, ids)
        misses = len(pool) - len(resident)
        cold = len(ids) - int(np.count_nonzero(known[ids]))
        known[ids] = True
        priority[ids] = scores[start:stop]
        if len(pool) > capacity:
            order = np.lexsort((pool, -priority[pool]))
            resident = pool[order[:capacity]]
        else:
            resident = pool
        if step >= warmup_batches:
            counts[step - warmup_batches] = len(ids), len(ids) - misses, cold, len(pool) - len(resident)

    first = int(batches[0]) + warmup_batches
    blocks = [
        {
            "first_batch": first + start,
            "stop_batch_exclusive": first + min(start + BLOCK_BATCHES, len(counts)),
            **_metrics(counts[start : start + BLOCK_BATCHES], row_bytes),
        }
        for start in range(0, len(counts), BLOCK_BATCHES)
    ]
    return {
        "capacity_rows": capacity,
        "row_bytes": row_bytes,
        "persistent_budget_bytes": capacity * row_bytes,
        "warmup_batches": warmup_batches,
        "measured_batches": len(counts),
        "first_measured_batch": first,
        "stop_batch_exclusive": int(batches[-1]) + 1,
        **_metrics(counts, row_bytes),
        "blocks": blocks,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compare(
    data: Path,
    scores_dir: Path,
    methods: Sequence[str],
    *,
    capacity: int = 2048,
    width: int = 896,
    warmup_batches: int = 100,
    include_lru: bool = True,
) -> Record:
    """Compare trained policies on the same verified stream without reading future targets."""
    if (
        not methods
        or len(set(methods)) != len(methods)
        or any(re.fullmatch("[a-z][a-z0-9_]*", name) is None for name in methods)
    ):
        raise ValueError("Specify distinct model names")
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = _sha256(manifest_path)
    hashes: dict[str, str] = {}
    arrays: dict[str, Array] = {}
    inputs = ["valid_batch.npy", "valid_token.npy", "known_before.npy"]
    if "frequency" in methods:
        inputs.append("valid_x.npy")
    for name in inputs:
        path = data / name
        hashes[name] = _sha256(path)
        if hashes[name] != manifest["array_sha256"].get(name):
            raise ValueError(f"Dataset digest mismatch for {name}")
        arrays[name] = np.load(path, allow_pickle=False, mmap_mode="r")
    batch, token, known = (arrays[name] for name in inputs[:3])
    alignment = {name: hashes[name] for name in inputs[:2]}
    results: dict[str, Record] = {}
    policies = [*methods, "lru"] if include_lru and "lru" not in methods else methods
    for name in policies:
        if name == "lru":
            result = simulate(batch, token, batch, known, capacity=capacity, width=width, warmup_batches=warmup_batches)
            result.update(policy_kind="simulator_control", prediction_timing=None)
            results[name] = result
            continue
        meta = json.loads((scores_dir / f"{name}.json").read_text(encoding="utf-8"))
        path = scores_dir / f"{name}_scores.npy"
        if (
            meta.get("method") != name
            or meta.get("alignment_sha256") != alignment
            or meta.get("score_sha256") != _sha256(path)
            or meta.get("data_manifest_sha256") != manifest_sha
        ):
            raise ValueError(f"Score digest, data manifest or validation row alignment mismatch for {name}")
        priority = np.load(path, allow_pickle=False, mmap_mode="r")
        if name == "frequency":
            # Normalize by the same current time for all candidates. This ranks by lifetime count
            # and avoids comparing scores normalized at different last-access times.
            if priority.shape != batch.shape or priority.dtype.kind not in "fiu" or not np.isfinite(priority).all():
                raise ValueError("Invalid normalized frequency scores")
            raw = arrays["valid_x.npy"]
            if raw.shape != (len(batch), 6):
                raise ValueError("Expected the six raw features")
            priority = raw[:, 3]
        result = simulate(batch, token, priority, known, capacity=capacity, width=width, warmup_batches=warmup_batches)
        result["policy_kind"] = "scored_policy"
        result["prediction_timing"] = meta["prediction_timing"]
        result["score_sha256"] = meta["score_sha256"]
        results[name] = result
    return {
        "protocol": {
            "initial_gpu_cache": "empty",
            "initial_host_moments": "tokens seen before validation",
            "retention": "last observed score, descending; ties use ascending token ID",
            "frequency_retention": "raw cumulative count for all candidates at the same decision time",
            "lru_retention": "last requested batch; ties use ascending token ID; no prediction call",
            "lookahead_batches": 0,
            "terminal_flush": False,
            "payload": "two FP32 AdamW moments per row; excludes weights, workspace and transfer overhead",
            "prediction_timing": "copied from online model scoring on validation batches, separate from simulation",
        },
        "input_sha256": hashes,
        "data_manifest_sha256": manifest_sha,
        "methods": results,
    }


def main() -> None:
    """Write a JSON comparison for the requested score files and cache budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", help="Default: all score files in --scores")
    parser.add_argument("--capacity", type=int, default=2048, help="Persistent optimizer-state rows")
    parser.add_argument("--width", type=int, default=896, help="Embedding dimension")
    parser.add_argument("--warmup-batches", type=int, default=100)
    parser.add_argument("--no-lru", action="store_true", help="Omit the automatic LRU simulator control")
    args = parser.parse_args()
    methods = args.methods or sorted(path.name.removesuffix("_scores.npy") for path in args.scores.glob("*_scores.npy"))
    result = compare(
        args.data,
        args.scores,
        methods,
        capacity=args.capacity,
        width=args.width,
        warmup_batches=args.warmup_batches,
        include_lru=not args.no_lru,
    )
    contents = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent, delete=False) as handle:
        handle.write(contents)
    Path(handle.name).replace(args.output)
    logging.basicConfig(level=logging.INFO)
    LOG.info("Replayed %d policies at %d persistent slots", len(result["methods"]), args.capacity)


if __name__ == "__main__":
    main()
