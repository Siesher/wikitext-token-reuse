"""Replay a RAM cache of dirty embedding rows backed by lazily materialized SSD state."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .cache import Array, Record, _offsets
from .data import file_sha
from .queue_study import _write_json

LOG = logging.getLogger(__name__)
ROW_BYTES = 3 * 2048 * 4
CAPACITIES = (8192, 7372, 6553, 4096)
POLICIES = ("frequency", "cat6", "lfu", "lru", "demand_lru")
DEPTH = 4
WARM = 200


@dataclass
class Trace:
    """Hold aligned requests, post-access causal scores and pre-existing backing state."""

    token: Array
    prob: Array
    count: Array
    known: Array
    offsets: Array
    first_batch: int

    @classmethod
    def from_arrays(cls, batch: Array, token: Array, prob: Array, count: Array, known: Array) -> Trace:
        offsets = _offsets(batch, token, known)
        if prob.shape != batch.shape or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
            raise ValueError("Invalid aligned return probabilities")
        if count.shape != batch.shape or not np.isfinite(count).all() or (count < 1).any():
            raise ValueError("Invalid aligned cumulative token counts")
        return cls(token, prob, count, known, offsets, int(batch[0]))

    def rows(self, step: int) -> slice:
        """Get the candidate slice for one observed batch."""
        return slice(self.offsets[step], self.offsets[step + 1])


def load(data: Path, models: Path) -> tuple[Trace, Record]:
    """Verify that the methods and observation arrays belong to the same chronological split."""
    manifest = json.loads((data / "manifest.json").read_text())
    model = json.loads((models / "cat6.json").read_text())
    names = ("valid_batch.npy", "valid_token.npy", "valid_x.npy", "known_before.npy")
    hashes = {name: file_sha(data / name) for name in names}
    if any(h != manifest["array_sha256"][name] for name, h in hashes.items()):
        raise ValueError("Trace file differs from its manifest")
    batch, token, x, known = [np.load(data / name, mmap_mode="r") for name in names]
    manifest_sha = file_sha(data / "manifest.json")
    score_file = models / "cat6_scores.npy"
    score_sha = file_sha(score_file)
    if (
        model["method"] != "cat6"
        or model["score_sha256"] != score_sha
        or model["data_manifest_sha256"] != manifest_sha
        or model["alignment_sha256"] != {k: hashes[k] for k in names[:2]}
    ):
        raise ValueError("CatBoost predictions do not match the trace")
    trace = Trace.from_arrays(batch, token, np.load(score_file, mmap_mode="r"), x[:, 3], known)
    return trace, {
        "input_sha256": {**hashes, "cat6_scores.npy": score_sha, "data_manifest": manifest_sha},
        "recorded_cat6_prediction_timing": model["prediction_timing"],
    }


def _pack(chunks: list[Array]) -> tuple[Array, Array]:
    offsets = np.r_[0, np.cumsum([len(x) for x in chunks], dtype=np.int64)]
    return np.concatenate(chunks).astype(np.int32, copy=False), offsets


class HostRanking:
    """Track past access statistics and rank residents plus current misses at commit time."""

    def __init__(self, trace: Trace, policy: str, capacity: int, queue: int) -> None:
        self.trace, self.policy, self.capacity, self.queue = trace, policy, capacity, queue
        n = len(trace.known)
        self.last = np.full(n, -1, dtype=np.int32)
        self.latest = np.zeros(n, dtype=np.float64)
        self.recent = np.zeros(n, dtype=np.float64)
        self.nearest = np.full(n, -1, dtype=np.int32)

    def observe(self, step: int, probabilities: Array) -> None:
        """Update history from the current batch, using the supplied causal ML scores."""
        cur = self.trace.rows(step)
        ids = self.trace.token[cur]
        if self.policy == "frequency":
            self.recent[ids] = 1.0 + self.recent[ids] * np.exp2(-(step - self.last[ids]) / 4.0)
        if self.policy == "cat6":
            self.latest[ids] = probabilities
        elif self.policy in ("lfu", "frequency"):
            self.latest[ids] = self.trace.count[cur]
        self.last[ids] = step

    def choose(self, step: int, resident: Array, misses: Array) -> tuple[Array, Array]:
        """Retain the nearest known uses first and fill remaining slots by policy score."""
        pool = np.concatenate((resident, misses))
        if len(pool) <= self.capacity:
            return pool, pool[:0]
        for future in range(step + self.queue, step, -1):
            self.nearest[self.trace.token[self.trace.rows(future)]] = future
        next_rank = np.where(self.nearest[pool] > step, self.nearest[pool] - step, self.queue + 1)
        if self.policy == "frequency":
            age = step - self.last[pool]
            score = 128.0 * self.latest[pool] / (self.trace.first_batch + step + 1) + self.recent[pool] * np.exp2(
                -age / 4.0
            )
        else:
            score = self.last[pool] if self.policy in ("lru", "demand_lru") else self.latest[pool]
        order = np.lexsort((pool, -self.last[pool], -score, next_rank))
        return pool[order[: self.capacity]], np.sort(pool[order[self.capacity :]])


def replay(
    trace: Trace, capacity: int, policy: str, *, warm: int = WARM, depth: int = DEPTH
) -> tuple[Record, dict[str, Array]]:
    """Produce actual per-batch read/write requests for one exact write-back policy.

    Only eviction ranking looks into the declared loader queue. All rows touched during a
    step become dirty, including reads from SSD. An unseen row is initialized by the caller.
    Previously cached rows may bypass new requests. A final checkpoint flush is excluded.
    """
    stop = len(trace.offsets) - 1 - depth
    if policy not in POLICIES or capacity <= 0 or depth < 0 or not 0 <= warm < stop:
        raise ValueError("Invalid policy, budget or episode bounds")
    n = len(trace.known)
    resident = np.empty(0, np.int32)
    present = np.zeros(n, bool)
    on_disk = trace.known.copy()
    queue = 0 if policy == "demand_lru" else depth
    ranking = HostRanking(trace, policy, capacity, queue)
    read_parts: list[Array] = []
    write_parts: list[Array] = []
    hits = cold = 0
    peak = 0
    initial_ids = initial_residents = np.empty(0, dtype=np.int32)

    for step in range(stop):
        if step == warm:
            initial_ids = np.flatnonzero(on_disk).astype(np.int32)
            initial_residents = resident.copy()
        cur = trace.rows(step)
        ids = trace.token[cur]
        misses = ids[~present[ids]]
        reads = misses[on_disk[misses]]
        ranking.observe(step, trace.prob[cur])
        keep, writes = ranking.choose(step, resident, misses)
        on_disk[writes] = True
        present[resident] = False
        resident = keep
        present[resident] = True
        if step >= warm:
            hits += len(ids) - len(misses)
            cold += len(misses) - len(reads)
            peak = max(peak, len(resident))
            read_parts.append(reads)
            write_parts.append(writes)
    read_ids, read_offsets = _pack(read_parts)
    write_ids, write_offsets = _pack(write_parts)
    request_offsets = trace.offsets[warm : stop + 1] - trace.offsets[warm]
    request_ids = trace.token[trace.offsets[warm] : trace.offsets[stop]].astype(np.int32, copy=False)
    read_n, write_n = len(read_ids), len(write_ids)
    if hits + cold + read_n != len(request_ids) or write_n != read_n + cold + len(initial_residents) - len(resident):
        raise AssertionError("Inconsistent dirty cache balances")
    events = {
        "batch_ids": np.arange(warm + trace.first_batch, stop + trace.first_batch, dtype=np.int32),
        "request_ids": request_ids,
        "request_offsets": request_offsets,
        "read_ids": read_ids,
        "read_offsets": read_offsets,
        "write_ids": write_ids,
        "write_offsets": write_offsets,
        "initial_residents": initial_residents,
        "initial_ids": initial_ids,
        "row_bytes": np.asarray(ROW_BYTES),
        "capacity": np.asarray(capacity),
    }
    per_batch = (np.diff(read_offsets) + np.diff(write_offsets)) * ROW_BYTES
    size = len(per_batch)
    periods = []
    for lo, hi in ((0, size // 2), (size // 2, size)):
        periods.append(int(per_batch[lo:hi].sum()))
    result = {
        "capacity_rows": capacity,
        "resident_payload_limit_bytes": capacity * ROW_BYTES,
        "peak_resident_rows_measured": peak,
        "initial_resident_rows": len(initial_residents),
        "terminal_resident_rows": len(resident),
        "initial_materialized_ssd_rows": len(initial_ids),
        "terminal_materialized_ssd_rows": int(on_disk.sum()),
        "queue_batches": queue,
        "requests": len(request_ids),
        "hits": hits,
        "hit_rate": hits / len(request_ids),
        "first_touch_initializations": cold,
        "read_rows": read_n,
        "write_rows": write_n,
        "read_bytes": read_n * ROW_BYTES,
        "write_bytes": write_n * ROW_BYTES,
        "traffic_bytes": (read_n + write_n) * ROW_BYTES,
        "half_traffic_bytes": periods,
        "p95_batch_traffic_bytes": int(np.quantile(per_batch, 0.95, method="higher")),
    }
    return result, events


def study(data: Path, models: Path, plans: Path) -> Record:
    """Replay all preselected budgets on the late WikiText partition and save event streams."""
    trace, receipt = load(data, models)
    plans.mkdir(parents=True, exist_ok=True)
    records: Record = {}
    for k in CAPACITIES:
        row: Record = {}
        for policy in POLICIES:
            result, events = replay(trace, k, policy)
            path = plans / f"{policy}-k{k}.npz"
            with NamedTemporaryFile(dir=plans, suffix=".npz", delete=False) as tmp:
                temporary = Path(tmp.name)
            try:
                np.savez(temporary, allow_pickle=False, **events)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            row[policy] = {**result, "plan_sha256": file_sha(path)}
            LOG.info("Replay %s K=%d, %d MiB", policy, k, result["traffic_bytes"] // 2**20)
        records[str(k)] = row
    strong = min(("frequency", "lfu", "lru"), key=lambda name: records["8192"][name]["traffic_bytes"])
    base = records["8192"][strong]
    return {
        **receipt,
        "warm_start_batch": trace.first_batch,
        "warm_batches": WARM,
        "measured_batches_half_open": [trace.first_batch + WARM, trace.first_batch + len(trace.offsets) - 1 - DEPTH],
        "row_bytes": ROW_BYTES,
        "queue_depth": DEPTH,
        "arms": records,
        "policy": {
            "frequency": "128 * cumulative token count / (absolute batch + 1) + EWMA of batch presence, half-life 4",
            "lfu": "raw cumulative token count",
            "lru": "most recent occurrence",
            "cat6": "last observed original CatBoost prediction of return within 100 batches",
            "demand_lru": "no loader queue, LRU among previous residents and all current unique requests",
            "ties": "known nearest queue use first; descending score, latest access then ascending token ID",
            "initial": "empty RAM and one valid SSD image per originally materialized row; deterministic initialization on first touch",
            "accounting": "dirty write-back, reads only on materialized misses, no final flush; all distinct inputs updated once per batch",
            "timing": "Replay consumes frozen score arrays; model inference timing is from the original prediction receipt.",
        },
        "strongest_rule_at_8192": strong,
        "candidate_capacity": 7372,
        "capacity_savings_pct": 100 * (1 - 7372 / 8192),
        "candidate_meets_traffic_at_least_ten_percent_smaller": records["7372"]["cat6"]["traffic_bytes"]
        <= base["traffic_bytes"],
        "best_rule_8192_traffic_bytes": base["traffic_bytes"],
    }


def main() -> None:
    """Generate an aggregate receipt and aligned hardware-ready I/O event plans."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--plans", type=Path, default=Path("artifacts/host-tier"))
    parser.add_argument("--output", type=Path, default=Path("reports/host-tier.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    _write_json(args.output, study(args.data, args.models, args.plans))


if __name__ == "__main__":
    main()
