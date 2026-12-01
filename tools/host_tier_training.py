"""Measure causal RAM/SSD placement inside complete next-token training steps."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from catboost import CatBoostClassifier
from catchup_gpu import adam, corpus
from host_tier_io import Window, fixture_ids, io_counters, load_window, open_backing, source_device, transfer, workspace
from queue_reference.model import Geometry
from queue_reference.trainer import SEED, decoder, tensor_digest

from token_reuse.cache import Array, Record
from token_reuse.data import STREAM_SHA, file_sha
from token_reuse.host_tier import DEPTH, ROW_BYTES, HostRanking, Trace, load
from token_reuse.host_tier_transfer import STARTS, episode
from token_reuse.queue_study import _write_json

LOG = logging.getLogger(__name__)
WIDTH = 2048
STEPS = 16
WARM = 4
ARMS = ("frequency-k8192", "cat6-k8192", "cat6-k7372")
TRANSFER_ARMS = ("frequency-k4096", "cat6-k3968")
WRITE_BUDGET = 5 * 2**29


def plan_path(plans: Path, arm: str, segment: int, second: bool) -> Path:
    """Identify the exact scored trace used for this training segment."""
    base = plans / str(STARTS[segment]) if second else plans
    return base / f"{arm}.npz"


def window_for(plans: Path, arm: str, segment: int, second: bool = False) -> Window:
    """Get the common sixteen-batch slice with an already populated placement."""
    w = load_window(plan_path(plans, arm, segment, second), 0 if second else segment)
    return Window(w.first, w.capacity, w.hot, w.known, w.requests[:STEPS], w.reads[:STEPS], w.writes[:STEPS])


def initialize(row: Array, token: int) -> None:
    """Initialize a reproducible FP32 input weight and two zero AdamW moments."""
    floats = row.view(np.float32)
    floats[:WIDTH] = np.random.default_rng(SEED + token).standard_normal(WIDTH, dtype=np.float32)
    floats[WIDTH:] = 0


class InputStore:
    """Retain updated rows in aligned RAM slots and synchronously read/write full rows on the backing device."""

    def __init__(self, fd: int, window: Window) -> None:
        self.fd = fd
        self.cache = workspace(window.capacity)
        self.scratch = workspace(1024)
        self.hot = {token: slot for slot, token in enumerate(sorted(window.hot))}
        self.known = window.known.copy()
        for token, slot in self.hot.items():
            initialize(self.cache[slot], token)
        for token in sorted(fixture_ids(window, False)):
            initialize(self.scratch[0], token)
            transfer(fd, token, self.scratch[0], True)
        os.fdatasync(fd)

    def gather(self, ids: Array) -> tuple[Array, list[int]]:
        """Gather independent writable working rows; uninitialized rows have known initial values."""
        reads = []
        for i, t in enumerate(ids.tolist()):
            if t in self.hot:
                self.scratch[i] = self.cache[self.hot[t]]
            elif t in self.known:
                transfer(self.fd, t, self.scratch[i], False)
                reads.append(t)
            else:
                initialize(self.scratch[i], t)
                self.known.add(t)
        return self.scratch[: len(ids)].view(np.float32).reshape(-1, 3, WIDTH), reads

    def commit(self, ids: Array, writes: Array) -> None:
        """Write every dirty eviction, including incoming rows that bypassed RAM."""
        active = {t: i for i, t in enumerate(ids.tolist())}
        free = []
        for t in writes.tolist():
            slot = self.hot.pop(t, None)
            if slot is not None:
                free.append(slot)
            row = self.scratch[active.pop(t)] if t in active else self.cache[slot]
            transfer(self.fd, t, row, True)
        for t, i in active.items():
            slot = self.hot.get(t)
            if slot is None:
                slot = free.pop()
                self.hot[t] = slot
            self.cache[slot] = self.scratch[i]
        if free:
            raise AssertionError("Lost a previously occupied RAM slot")

    def verify(self, window: Window) -> str:
        """Fingerprint every trained row and check nonrequested warm evictions after timing."""
        touched = set().union(*window.requests)
        evicted = set().union(*window.writes)
        digest = hashlib.sha256()
        for t in sorted(touched | evicted):
            if t in self.hot:
                row = self.cache[self.hot[t]]
            else:
                row = self.scratch[0]
                transfer(self.fd, t, row, False)
            if t in touched:
                digest.update(memoryview(row))
            else:
                initialize(self.scratch[1], t)
                if not np.array_equal(row, self.scratch[1]):
                    raise AssertionError("Nonrequested warm row changed on SSD")
        return digest.hexdigest()


class Step:
    """Run exact lazy fused input AdamW and a causal reference body with Muon matrix updates."""

    def __init__(self, vocab: int) -> None:
        device = torch.device("cuda")
        self.body, self.muon, self.adam = decoder(Geometry(width=128), 1, device)
        self.project = torch.nn.Linear(WIDTH, 128, bias=False, device=device)
        self.muon.add_param_group({"params": [self.project.weight]})
        self.last = np.zeros(vocab, dtype=np.int32)
        self.counters = torch.arange(STEPS + 1, dtype=torch.float32, device=device)
        self.nll: list[float] = []

    def advance(self, step: int, ids: Array, inverse: Array, tokens: Array, work: Array) -> None:
        """Replay zero steps since each last touch and apply a synchronized nonzero optimizer step."""
        self.muon.zero_grad(set_to_none=True)
        self.adam.zero_grad(set_to_none=True)
        order = np.argsort(self.last[ids], kind="stable")
        previous = self.last[ids[order]]
        packed = torch.from_numpy(np.ascontiguousarray(work[order].transpose(1, 0, 2))).cuda()
        zero = torch.zeros_like(packed[0])
        for counter in range(int(previous[0]) + 1, step):
            count = int(previous.searchsorted(counter, side="left"))
            adam(packed[:, :count], zero[:count], self.counters[counter])
        leaf = packed[0].detach().requires_grad_()
        lookups = torch.from_numpy(np.argsort(order)[inverse]).cuda()
        targets = torch.from_numpy(tokens.astype(np.int64, copy=False)).cuda()
        loss = self.body(self.project(leaf), lookups, targets)
        loss.backward()
        if leaf.grad is None:
            raise AssertionError("No input gradient")
        with torch.no_grad():
            adam(packed, leaf.grad.contiguous(), self.counters[step])
            self.muon.step()
            self.adam.step()
        work[order] = packed.cpu().numpy().transpose(1, 0, 2)
        self.last[ids] = step
        self.nll.append(float(loss.detach()))

    def fingerprints(self) -> dict[str, str]:
        """Fingerprint all body/projection weights and tensor-valued optimizer state."""
        parameters = list(self.body.parameters()) + [self.project.weight]
        return {
            "body_projection": tensor_digest(parameters),
            "muon_and_adam": tensor_digest(
                value
                for optimizer in (self.muon, self.adam)
                for p in parameters
                for value in optimizer.state.get(p, {}).values()
                if isinstance(value, torch.Tensor)
            ),
        }


def measure(args: argparse.Namespace, fd: int, window: Window, trace: Trace, ordered: Array, features: Array) -> Record:
    """Measure live policy decisions, NVMe service, transfers, forward/backward and both optimizers."""
    policy = args.arm.split("-")[0]
    ranking = HostRanking(trace, policy, window.capacity, DEPTH)
    start = window.first - trace.first_batch
    for i in range(start):
        ranking.observe(i, trace.prob[trace.rows(i)])
    model = CatBoostClassifier()
    if policy == "cat6":
        model.load_model(str(args.models / "cat6.cbm"))
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    backend = Step(len(trace.known))
    rows = InputStore(fd, window)
    resident = np.array(sorted(window.hot), dtype=np.int32)
    initial_io = io_counters()
    durations = []
    predicts = []
    counts = [0, 0]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i, tokens in enumerate(ordered):
        begin = perf_counter()
        ids, inverse = np.unique(tokens, return_inverse=True)
        work, reads = rows.gather(ids)
        backend.advance(i + 1, ids, inverse, tokens, work)
        index = start + i
        cur = trace.rows(index)
        tick = perf_counter()
        prob = model.predict_proba(features[cur], thread_count=1)[:, 1] if policy == "cat6" else trace.prob[cur]
        ranking.observe(index, prob)
        misses = np.array([t for t in ids.tolist() if t not in rows.hot], dtype=ids.dtype)
        resident, writes = ranking.choose(index, resident, misses)
        predicts.append((perf_counter() - tick) * 1000)
        rows.commit(ids, writes)
        torch.cuda.synchronize()
        durations.append((perf_counter() - begin) * 1000)
        if ids.tolist() != window.requests[i] or reads != window.reads[i] or writes.tolist() != window.writes[i]:
            raise AssertionError("Live policy decisions disagree with the independent trace")
        counts[0] += len(reads)
        counts[1] += len(writes)
    flush = perf_counter()
    os.fdatasync(fd)
    flush_ms = (perf_counter() - flush) * 1000
    final_io = io_counters()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if not np.isfinite(backend.nll).all():
        raise FloatingPointError("Nonfinite loss")
    return {
        "arm": args.arm,
        "segment": args.segment,
        "repeat": args.repeat,
        "first_batch": window.first,
        "requests": sum(map(len, window.requests)),
        "reads": counts[0],
        "writes": counts[1],
        "logical_bytes": [n * ROW_BYTES for n in counts],
        "device_io_bytes_before_validation": {k: final_io[k] - initial_io[k] for k in initial_io},
        "state_sha256": {**backend.fingerprints(), "touched_input_weights_and_moments": rows.verify(window)},
        "train_nll": backend.nll,
        "warmup_steps": WARM,
        "measured_steps": STEPS - WARM,
        "median_ms": median(durations[WARM:]),
        "mean_ms": float(np.mean(durations[WARM:])),
        "p95_ms": float(np.quantile(durations[WARM:], 0.95)),
        "step_ms": durations,
        "flush_ms": flush_ms,
        "mean_live_policy_ms": float(np.mean(predicts[WARM:])),
        "resident_row_bytes": window.capacity * ROW_BYTES,
        "peak_cuda_allocated": torch.cuda.max_memory_allocated(),
        "peak_process_rss_bytes": rss,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
    }


def time_comparison(cases: list[Record], control: str, candidate: str) -> Record:
    """Compare equally sized batches from both repeats and retain descriptive threshold outcomes."""
    windows: list[Record] = []
    for segment in (0, 1):
        times = {}
        for arm in (control, candidate):
            subset = [c for c in cases if c["segment"] == segment and c["arm"] == arm]
            timed = np.asarray([t for case in subset for t in case["step_ms"][case["warmup_steps"] :]])
            if not timed.size:
                raise ValueError(f"No timed observations for {arm} on segment {segment}")
            times[arm] = {"n": len(timed), "mean_ms": float(timed.mean()), "p95_ms": float(np.quantile(timed, 0.95))}
        deltas = {key: 100 * (times[candidate][key] / times[control][key] - 1) for key in ("mean_ms", "p95_ms")}
        windows.append({"segment": segment, "timing": times, "change_pct": deltas})
    return {
        "control": control,
        "candidate": candidate,
        "windows": windows,
        "both_windows_at_or_below_control": {
            key: all(w["change_pct"][key] <= 0 for w in windows) for key in ("mean_ms", "p95_ms")
        },
        "both_windows_within_five_percent": {
            key: all(w["change_pct"][key] <= 5 for w in windows) for key in ("mean_ms", "p95_ms")
        },
        "scope": "Pool post-warmup steps within each window across the two process orders; timing varies by run.",
    }


def run(args: argparse.Namespace) -> Record:
    """Prepare immutable ordered batches, then start a fresh training process for each arm."""
    args.work_dir.mkdir(parents=True, exist_ok=True)
    name, fs, model = source_device(args.work_dir)
    if not name.startswith("nvme"):
        raise ValueError(f"Expected NVMe backing, found {name}")
    arms = TRANSFER_ARMS if args.transfer else ARMS
    windows = {(a, s): window_for(args.plans, a, s, args.transfer) for a in arms for s in (0, 1)}
    total_writes = (
        args.repeats * ROW_BYTES * sum(len(fixture_ids(w, False)) + sum(map(len, w.writes)) for w in windows.values())
    )
    if total_writes > WRITE_BUDGET:
        raise ValueError("Exceeded the prespecified device payload write budget")
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    cases: list[Record] = []
    with tempfile.TemporaryDirectory(dir=args.work_dir) as temporary:
        root = Path(temporary)
        if args.transfer:
            digest = file_sha(args.tokens)
            verified = json.loads(Path("reports/queue-timing.json").read_text())["input_sha256"]["fresh_tokens.npy"]
            if digest != verified:
                raise ValueError("Unexpected second-shard token file")
            stream = np.load(args.tokens, mmap_mode="r", allow_pickle=False)
            full = stream[: len(stream) // 1024 * 1024].reshape(-1, 1024)
            model_file = CatBoostClassifier()
            model_file.load_model(str(args.models / "cat6.cbm"))
            for seg, begin in enumerate(STARTS):
                trace, features = episode(stream, begin, model_file)
                window = windows[arms[0], seg]
                required = window.first - begin + STEPS + DEPTH
                count = trace.offsets[required]
                np.savez(
                    root / f"features-{seg}.npz",
                    x=features[:count],
                    token=trace.token[:count],
                    offsets=trace.offsets[: required + 1],
                    prob=trace.prob[:count],
                    known=trace.known,
                    first_batch=begin,
                )
        else:
            full = corpus(args.source_cache)
            digest = STREAM_SHA
        for seg in (0, 1):
            start = windows[arms[0], seg].first
            np.save(root / f"tokens-{seg}.npy", full[start : start + STEPS])
        del full
        for rep in range(args.repeats):
            for seg in (0, 1):
                order = arms if (seg + rep) % 2 == 0 else tuple(reversed(arms))
                for arm in order:
                    LOG.info("Training segment %d replica %d using %s", seg, rep, arm)
                    result = root / "case.json"
                    command = [
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        "--arm",
                        arm,
                        "--segment",
                        str(seg),
                        "--repeat",
                        str(rep),
                        "--data",
                        str(args.data),
                        "--models",
                        str(args.models),
                        "--plans",
                        str(args.plans),
                        "--work-dir",
                        str(root),
                        "--output",
                        str(result),
                    ]
                    if args.transfer:
                        command.append("--transfer")
                    subprocess.run(command, env=env, check=True)
                    cases.append(json.loads(result.read_text()))
    for seg in (0, 1):
        set_cases = [case for case in cases if case["segment"] == seg]
        for case in set_cases[1:]:
            if case["state_sha256"] != set_cases[0]["state_sha256"] or case["train_nll"] != set_cases[0]["train_nll"]:
                raise AssertionError(f"Loss or state mismatch in segment {seg}")
    return {
        "hardware": {"gpu": cases[0]["gpu"], "device": name, "ssd_model": model, "filesystem": fs},
        "corpus_content_hash_scope": "NPY file" if args.transfer else "raw int32 stream",
        "corpus_stream_sha256": digest,
        "catboost_model_sha256": file_sha(args.models / "cat6.cbm"),
        "plan_sha256": {
            str(path.relative_to(args.plans)): file_sha(path)
            for path in {plan_path(args.plans, a, s, args.transfer) for a in arms for s in (0, 1)}
        },
        "width": WIDTH,
        "body_width": 128,
        "depth": 1,
        "contexts_per_batch": 8,
        "context": 128,
        "targets_per_batch": 1016,
        "seed": SEED,
        "row_bytes": ROW_BYTES,
        "steps_per_process": STEPS,
        "time_comparison": time_comparison(cases, arms[0], arms[-1]),
        "fixture_and_runtime_logical_bytes_written": total_writes,
        "protocol": "Saturated RAM placement and observable policy statistics are warmed from real prior inputs. "
        "Model and input optimizer restart identically at each window. File extents needed before a first write are "
        "initialized outside timing. Direct synchronous real SSD I/O. Cat6 inference and placement computed live "
        "over preassembled causal features. First four complete optimizer steps excluded from wall time, all sixteen "
        "included in byte and digest checks. Fresh subprocess per arm, execution order alternates by window and repeat.",
        "cases": cases,
    }


def main() -> None:
    """Run the full-step comparison on an NVMe-backed Linux filesystem and CUDA GPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/host-tier-e2e"))
    parser.add_argument("--source-cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--data", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--repeats", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--transfer", action="store_true", help="Repeat on two separately frozen second-shard episodes."
    )
    parser.add_argument("--tokens", type=Path, default=Path("artifacts/queue-timing/fresh_tokens.npy"))
    parser.add_argument("--arm", choices=(*ARMS, *TRANSFER_ARMS))
    parser.add_argument("--segment", type=int, choices=(0, 1), default=0)
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()
    if args.plans is None:
        args.plans = Path("artifacts/host-tier-transfer" if args.transfer else "artifacts/host-tier")
    if args.output is None:
        args.output = Path(
            "reports/host-tier-training-transfer.json" if args.transfer else "reports/host-tier-training.json"
        )
    logging.basicConfig(level=logging.INFO)
    if args.arm is None:
        result = run(args)
    else:
        if args.transfer:
            with np.load(args.work_dir / f"features-{args.segment}.npz", allow_pickle=False) as z:
                features = z["x"]
                trace = Trace(z["token"], z["prob"], features[:, 3], z["known"], z["offsets"], int(z["first_batch"]))
        else:
            trace, _ = load(args.data, args.models)
            features = np.load(args.data / "valid_x.npy", mmap_mode="r")
        window = window_for(args.plans, args.arm, args.segment, args.transfer)
        ordered = np.load(args.work_dir / f"tokens-{args.segment}.npy")
        _, fs, _ = source_device(args.work_dir)
        with tempfile.TemporaryDirectory(dir=args.work_dir) as folder:
            fd = open_backing(Path(folder) / "rows", buffered=False, btrfs=fs == "btrfs")
            try:
                result = measure(args, fd, window, trace, ordered, features)
            finally:
                os.close(fd)
    _write_json(args.output, result)


if __name__ == "__main__":
    main()
