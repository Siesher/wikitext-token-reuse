"""Compute the offline, whole-pool capacity limit for the batched optimizer-state cache."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Callable

import numpy as np

from .article_gate import ROW_BYTES
from .cache import Array, Record
from .data import file_sha


@dataclass
class OfflineWindow:
    """Future touches and reachable warm rows for one fixed measured interval."""

    requests: list[Array]
    following: list[Array]
    first_use: Array
    warm_rows: Array
    cold: int

    @classmethod
    def prepare(cls, tokens: Array, batch_size: int, start: int, warmup: int, stop: int) -> OfflineWindow:
        """Index simultaneous requests and first-ever touches in a half-open corpus window."""
        if tokens.ndim != 1 or tokens.dtype.kind not in "iu" or batch_size <= 0:
            raise ValueError("Expected a one-dimensional integer token stream and positive batch size")
        first = start + warmup
        if not (0 <= start <= first < stop <= tokens.size // batch_size):
            raise ValueError("Invalid window or warmup")
        prefix = tokens[: stop * batch_size]
        if prefix.min() < 0:
            raise ValueError("Expected nonnegative token IDs")
        warm_rows = np.unique(prefix[start * batch_size : first * batch_size])
        prior_ids = np.unique(prefix[: first * batch_size])
        batches = prefix[first * batch_size :].reshape(-1, batch_size)
        requests = [np.unique(batch) for batch in batches]
        first_use = np.full(int(prefix.max()) + 1, len(batches), dtype=np.int64)
        following = []
        for step in reversed(range(len(requests))):
            ids = requests[step]
            following.append(first_use[ids])
            first_use[ids] = step
        seen = first_use < len(batches)
        seen[prior_ids] = False
        return cls(requests, following[::-1], first_use, warm_rows, int(seen.sum()))

    def simulate(self, capacity: int) -> Record:
        """Minimize misses when there is bypass, unit-sized rows and no terminal flush.

        After an update keep the earliest next touches in the union of old residents and
        current requests. Exchanging a later retained touch for an earlier one cannot lose
        hits: at the earlier touch its saved miss can pay for any later miss of the other row.
        Simultaneous next touches can be exchanged at that batch boundary.

        Warmup transfers have zero measured cost. Any subset of warm rows of size up to
        capacity is reachable by reserving its slots on first touch and evicting fillers.
        Thus even the measured initial residents are optimized with hindsight. Every updated
        row becomes dirty and an eviction costs one write, including bypass of a new row.
        """
        if capacity < 0:
            raise ValueError("Expected a nonnegative capacity")
        nearest = self.first_use.copy()

        def retain(pool: Array) -> Array:
            if capacity == 0:
                return pool[:0]
            if pool.size <= capacity:
                return pool
            return pool[np.argpartition(nearest[pool], capacity - 1)[:capacity]]

        resident = retain(self.warm_rows)
        present = np.zeros(nearest.shape, dtype=bool)
        present[resident] = True
        initial = len(resident)
        misses = 0
        for ids, next_uses in zip(self.requests, self.following, strict=True):
            absent = ids[~present[ids]]
            misses += len(absent)
            nearest[ids] = next_uses
            if absent.size:
                present[resident] = False
                resident = retain(np.concatenate((resident, absent)))
                present[resident] = True
        reads = misses - self.cold
        writes = misses + initial - len(resident)
        # If a policy can deliberately start underfilled, it can avoid at most initial
        # measured writes relative to the full-start optimum. Its misses cannot be lower.
        return {
            "capacity_rows": capacity,
            "initial_rows": initial,
            "terminal_rows": len(resident),
            "misses": misses,
            "cold_misses": self.cold,
            "h2d_rows": reads,
            "d2h_rows": writes,
            "traffic_bytes": (reads + writes) * ROW_BYTES,
            "optional_initial_fill_lower_bound_bytes": (reads + max(0, misses - len(resident))) * ROW_BYTES,
        }


def _minimum(high: int, fits: Callable[[int], bool]) -> int:
    """Return the first feasible capacity on a monotone integer frontier."""
    if not fits(high):
        raise ValueError("Offline oracle did not match the recorded control")
    low = -1
    while high - low > 1:
        middle = (high + low) // 2
        if fits(middle):
            high = middle
        else:
            low = middle
    return high


def run_study(token_path: Path, baseline_path: Path) -> Record:
    """Bracket matched-traffic capacity against rule and learned policies on both original windows."""
    baseline = json.loads(baseline_path.read_text())
    token_hash = file_sha(token_path)
    if token_hash != baseline["input_sha256"]["fresh_tokens.npy"]:
        raise ValueError("The input token file does not match the published control")
    tokens = np.load(token_path, mmap_mode="r")
    periods: Record = {}
    for name, (start, stop) in baseline["periods_half_open"].items():
        trace = OfflineWindow.prepare(tokens, 1024, start, baseline["warmup_batches"], stop)
        optimum = cache(trace.simulate)
        period: Record = {}
        for depth, evaluation in baseline["periods"][name].items():
            models = evaluation["cache"]["2048"]
            targets = {"rule": "control", "best_observed_causal": min(models, key=lambda k: models[k]["traffic_bytes"])}
            frontiers: Record = {}
            for label, method in targets.items():
                ref = models[method]
                if ref["row_bytes"] != ROW_BYTES or ref["cold_misses"] != trace.cold:
                    raise ValueError("Cold initialization or row size differs from the recorded control")
                budget = ref["traffic_bytes"]
                cap = _minimum(2048, lambda c: optimum(c)["traffic_bytes"] <= budget)
                relaxed = _minimum(2048, lambda c: optimum(c)["optional_initial_fill_lower_bound_bytes"] <= budget)
                frontiers[label] = {
                    "comparator": method,
                    "comparator_capacity_rows": 2048,
                    "traffic_budget_bytes": budget,
                    "minimum_full_cache_rows": cap,
                    "max_savable_persistent_bytes": (2048 - cap) * ROW_BYTES,
                    "arbitrary_initial_fill_minimum_rows_lower_bound": relaxed,
                    "optimum_at_minimum": optimum(cap),
                    "optimum_one_fewer": optimum(cap - 1) if cap else None,
                }
            period[depth] = frontiers
        periods[name] = {
            "window_batches_half_open": [start, stop],
            "warmup_batches": baseline["warmup_batches"],
            "requests": sum(len(ids) for ids in trace.requests),
            "offline_at_2048": optimum(2048),
            "targets_by_queue_depth": period,
        }
    return {
        "scope": "Offline upper limit on savable persistent moment slots; no timing or process VRAM measurement.",
        "protocol": "Optimize initial contents over rows touched in warmup. Fill every available slot. "
        "Allow bypass after simultaneous batch requests. Every evicted row is dirty. No terminal flush.",
        "input_sha256": token_hash,
        "control_report_sha256": file_sha(baseline_path),
        "row_bytes": ROW_BYTES,
        "periods": periods,
    }


def main() -> None:
    """Write an aggregate receipt from the archived token stream and queue timing benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=Path, default=Path("artifacts/queue-timing/fresh_tokens.npy"))
    parser.add_argument("--baseline", type=Path, default=Path("reports/queue-timing.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/batch-oracle.json"))
    args = parser.parse_args()
    result = run_study(args.tokens, args.baseline)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
