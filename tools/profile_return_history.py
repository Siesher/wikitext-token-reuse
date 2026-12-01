"""Time online return-history feature extraction on the original WikiText validation trace."""

from __future__ import annotations

import argparse
import json
import logging
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from token_reuse.cache import _offsets
from token_reuse.return_history import ReturnHistoryState


def profile(data: Path, repeats: int = 5, warmup: int = 100) -> dict[str, object]:
    """Replay sorted unique IDs and measure the incremental CPU feature cost per batch.

    Each pass starts with empty state. The first batches fill the delayed queue and
    are excluded from timing. State payload excludes temporary arrays and Python objects.
    """
    batches, tokens, known = (
        np.load(data / name, mmap_mode="r", allow_pickle=False)
        for name in ("valid_batch.npy", "valid_token.npy", "known_before.npy")
    )
    offsets = _offsets(batches, tokens, known)
    if repeats < 1 or not 100 <= warmup < len(offsets) - 1:
        raise ValueError("Expected at least one pass and one timed batch after the 100-batch warmup")
    inputs = [tokens[left:right] for left, right in zip(offsets[:-1], offsets[1:], strict=True)]
    medians: list[float] = []
    p95s: list[float] = []
    max_bytes = 0
    for _ in range(repeats):
        state = ReturnHistoryState(horizon=100)
        timings = []
        for step, ids in enumerate(inputs):
            begin = perf_counter_ns()
            state.update(ids)
            elapsed = perf_counter_ns() - begin
            if step >= warmup:
                timings.append(elapsed / 1_000)
                max_bytes = max(max_bytes, state.payload_bytes)
        medians.append(float(np.median(timings)))
        p95s.append(float(np.percentile(timings, 95)))
    return {
        "scope": "CPU update and extraction of three features from presorted unique IDs, excluding CatBoost and I/O",
        "environment": {"machine": platform.machine(), "numpy": np.__version__, "python": platform.python_version()},
        "warmup_batches": warmup,
        "timed_batches_per_pass": len(inputs) - warmup,
        "timed_observations_per_pass": int(len(tokens) - offsets[warmup]),
        "median_us_per_batch_by_pass": medians,
        "p95_us_per_batch_by_pass": p95s,
        "max_persistent_array_bytes": max_bytes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/data"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("%s", json.dumps(profile(args.data), indent=2))
