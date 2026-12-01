"""Measure synchronous row-service time for fixed WikiText RAM-tier decisions on a local NVMe."""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import mmap
import os
import resource
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ROW_BYTES = 24 * 1024
WORDS = ROW_BYTES // 4
PAGE = mmap.PAGESIZE
SAMPLES = 24
WRITE_LIMIT = 4 * 2**30
ARMS = ("frequency-k8192", "cat6-k8192", "cat6-k7372", "os-mmap")
TRANSFER_ARMS = ("frequency-k4096", "cat6-k4096", "cat6-k4032", "cat6-k3968")
Array = NDArray[Any]
Record = dict[str, Any]


@dataclass
class Window:
    """Requests and real row transfers for one fixed contiguous measurement."""

    first: int
    capacity: int
    hot: set[int]
    known: set[int]
    requests: list[list[int]]
    reads: list[list[int]]
    writes: list[list[int]]


def load_window(path: Path, segment: int) -> Window:
    """Reconstruct RAM residents and lazy backed rows at the named measurement boundary."""
    with np.load(path, allow_pickle=False) as data:
        if segment not in (0, 1) or int(data["row_bytes"]) != ROW_BYTES:
            raise ValueError("Invalid segment or physical row width")
        batches = data["batch_ids"]
        start = 0 if segment == 0 else len(batches) // 2
        stop = start + SAMPLES
        if stop > len(batches) or not np.all(np.diff(batches[:stop]) == 1):
            raise ValueError("Incomplete or discontinuous batch window")
        hot, known = set(map(int, data["initial_residents"])), set(map(int, data["initial_ids"]))
        known.update(hot)
        segments = {}
        for name in ("request", "read", "write"):
            ids, offsets = data[f"{name}_ids"], data[f"{name}_offsets"]
            if len(offsets) != len(batches) + 1 or offsets[0] != 0 or offsets[-1] != len(ids):
                raise ValueError(f"Bad offsets for {name}")
            segments[name] = [ids[offsets[b] : offsets[b + 1]].tolist() for b in range(stop)]
        for req, writes in zip(segments["request"][:start], segments["write"][:start], strict=True):
            hot.update(req)
            hot.difference_update(writes)
            known.update(req)
        cap = int(data["capacity"])
        if len(hot) != cap:
            raise ValueError("Expected a saturated initial RAM tier")
        return Window(
            int(batches[start]), cap, hot, known, *(segments[n][start:stop] for n in ("request", "read", "write"))
        )


def fixture_ids(window: Window, buffered: bool) -> set[int]:
    """Rows needing a pre-existing, real extent before the first timed load."""
    requested = set().union(*window.requests)
    if buffered:
        return window.known & requested
    written: set[int] = set()
    initial: set[int] = set()
    for reads, writes in zip(window.reads, window.writes, strict=True):
        initial.update(set(reads) - written)
        written.update(writes)
    return initial


def row_seed(token: int) -> int:
    """Mix a token ID into a deterministic dense initial row."""
    return ((token + 1) * 2654435761) & 0xFFFFFFFF


def update_mask(batch: int) -> int:
    """Mix a batch ID for a reversible full-row surrogate update."""
    return ((batch + 1) * 2246822519) & 0xFFFFFFFF


def transfer(fd: int, token: int, row: Array, write: bool) -> None:
    """Transfer the entire aligned row. Short direct I/O invalidates the run."""
    method = os.pwritev if write else os.preadv
    if method(fd, [row], token * ROW_BYTES) != ROW_BYTES:
        raise OSError("Short row I/O")


def resident_pages(mapping: mmap.mmap) -> int:
    """Count resident file pages without faulting them into the page cache."""
    address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
    flags = (ctypes.c_ubyte * ((len(mapping) + PAGE - 1) // PAGE))()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.mincore(ctypes.c_void_p(address), ctypes.c_size_t(len(mapping)), flags) != 0:
        raise OSError(ctypes.get_errno(), "mincore")
    return int(np.count_nonzero(np.ctypeslib.as_array(flags) & 1))


def io_counters() -> dict[str, int]:
    """Read Linux per-process storage-layer counters."""
    values = dict(line.split(":") for line in Path("/proc/self/io").read_text().splitlines())
    return {key: int(values[key]) for key in ("read_bytes", "write_bytes")}


def open_backing(path: Path, buffered: bool, btrfs: bool) -> int:
    """Create one owned backing file, disabling checksums and COW only for this private Btrfs inode."""
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR | (0 if buffered else os.O_DIRECT), 0o600)
    try:
        if btrfs:
            getflags, setflags, nocow = 0x80086601, 0x40086602, 0x800000
            flags = struct.unpack("I", fcntl.ioctl(fd, getflags, bytes(4)))[0]
            fcntl.ioctl(fd, setflags, struct.pack("I", flags | nocow))
            if not struct.unpack("I", fcntl.ioctl(fd, getflags, bytes(4)))[0] & nocow:
                raise RuntimeError("Could not verify per-file Btrfs NOCOW")
        return fd
    except BaseException:
        os.close(fd)
        raise


def workspace(rows: int) -> Array:
    """Allocate page-aligned, anonymous, contiguous row slots."""
    return np.ndarray((rows, WORDS), dtype=np.uint32, buffer=mmap.mmap(-1, rows * ROW_BYTES))


def service(window: Window, fd: int, *, buffered: bool) -> Record:
    """Time row accesses and a full-row XOR update. Verify every final requested/evicted row."""
    base = np.random.default_rng(42).integers(0, 2**32, WORDS, dtype=np.uint32)
    scratch = workspace(1 if buffered else max(map(len, window.requests)))
    initialized = fixture_ids(window, buffered)
    touched = set().union(*window.requests)
    logical_rows = max(touched | window.hot | set().union(*window.writes)) + 1
    os.ftruncate(fd, logical_rows * ROW_BYTES)
    for token in sorted(initialized):
        np.bitwise_xor(base, row_seed(token), out=scratch[0])
        transfer(fd, token, scratch[0], True)
    os.fdatasync(fd)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    hot: dict[int, int] = {}
    free: list[int] = []
    cache = workspace(1 if buffered else window.capacity)
    mapping = mmap.mmap(fd, logical_rows * ROW_BYTES, access=mmap.ACCESS_WRITE if buffered else mmap.ACCESS_COPY)
    mapped = np.ndarray((logical_rows, WORDS), dtype=np.uint32, buffer=mapping)
    mapping.madvise(mmap.MADV_RANDOM)
    if buffered:
        # Seed the demand-paged control with the same useful warm rows as the frequency plan.
        # Reading one word per page faults in every useful byte without prefetching adjacent rows.
        for token in sorted(window.hot & touched):
            mapped[token, :: PAGE // 4].sum(dtype=np.uint64)
    else:
        for slot, token in enumerate(sorted(window.hot)):
            hot[token] = slot
            np.bitwise_xor(base, row_seed(token), out=cache[slot])
    before_pages = resident_pages(mapping)
    before_io = io_counters()
    held: list[float] = []
    service_ms: list[float] = []
    seen = set(window.known & touched)
    masks: dict[int, int] = {}
    try:
        for index, (req, reads, writes) in enumerate(zip(window.requests, window.reads, window.writes, strict=True)):
            mask = update_mask(window.first + index)
            begin = time.perf_counter_ns()
            syscall_ns = 0
            if buffered:
                for token in req:
                    row = mapped[token]
                    if token not in seen:
                        np.bitwise_xor(base, row_seed(token), out=row)
                        seen.add(token)
                    np.bitwise_xor(row, mask, out=row)
                del row
            else:
                pending: dict[int, int] = {}
                expected_reads = set(reads)
                for token in req:
                    if token in hot:
                        row = cache[hot[token]]
                    else:
                        pending[token] = len(pending)
                        row = scratch[pending[token]]
                        if token in expected_reads:
                            tick = time.perf_counter_ns()
                            transfer(fd, token, row, False)
                            syscall_ns += time.perf_counter_ns() - tick
                            expected_reads.remove(token)
                        else:
                            if token in seen:
                                raise AssertionError("Previously initialized cold row was not read")
                            np.bitwise_xor(base, row_seed(token), out=row)
                            seen.add(token)
                    np.bitwise_xor(row, mask, out=row)
                if expected_reads:
                    raise AssertionError("Unconsumed planned reads")
                for token in writes:
                    if token in hot:
                        slot = hot.pop(token)
                        row = cache[slot]
                        free.append(slot)
                    else:
                        row = scratch[pending.pop(token)]
                    tick = time.perf_counter_ns()
                    transfer(fd, token, row, True)
                    syscall_ns += time.perf_counter_ns() - tick
                for token, src in pending.items():
                    slot = free.pop()
                    cache[slot] = scratch[src]
                    hot[token] = slot
                if len(hot) != window.capacity:
                    raise AssertionError("RAM cache population changed")
            held.append((time.perf_counter_ns() - begin) / 1e6)
            service_ms.append(syscall_ns / 1e6)
            for token in req:
                masks[token] = masks.get(token, 0) ^ mask
        tick = time.perf_counter_ns()
        os.fdatasync(fd)
        flush_ms = (time.perf_counter_ns() - tick) / 1e6
        after_io = io_counters()
        after_pages = resident_pages(mapping)
        high_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if not buffered and before_pages:
            raise RuntimeError("Private backing file was not cold before direct I/O")
        digest = hashlib.sha256()
        for token in sorted(touched | set().union(*window.writes)):
            expected = np.bitwise_xor(base, row_seed(token) ^ masks.get(token, 0))
            if buffered:
                # The OS baseline never reads or writes stale untouched warm evictions.
                if token not in touched:
                    continue
                actual = mapped[token]
            elif token in hot:
                actual = cache[hot[token]]
            else:
                transfer(fd, token, scratch[0], False)
                actual = scratch[0]
            if not np.array_equal(actual, expected):
                raise AssertionError(f"Final row differs for token {token}")
            if token in touched:
                digest.update(actual)
            del actual
        return {
            "first_batch": window.first,
            "batches": len(held),
            "requested_unique_rows": len(touched),
            "requests": sum(map(len, window.requests)),
            "cache_capacity_bytes": None if buffered else cache.nbytes,
            "scratch_capacity_bytes": scratch.nbytes,
            "setup_file_write_bytes": len(initialized) * ROW_BYTES,
            "planned_read_bytes": None if buffered else sum(map(len, window.reads)) * ROW_BYTES,
            "planned_write_bytes": None if buffered else sum(map(len, window.writes)) * ROW_BYTES,
            "linux_io_bytes": {k: after_io[k] - before_io[k] for k in before_io},
            "page_cache_before_bytes": before_pages * PAGE,
            "page_cache_after_bytes": after_pages * PAGE,
            "peak_process_rss_bytes": high_rss,
            "batch_service_ms": held,
            "batch_service_median_ms": float(np.median(held)),
            "batch_service_p95_ms": float(np.percentile(held, 95)),
            "direct_syscall_ms": sum(service_ms) if not buffered else None,
            "terminal_fdatasync_ms": flush_ms,
            "window_with_fdatasync_ms": sum(held) + flush_ms,
            "verified_requested_state_sha256": digest.hexdigest(),
        }
    finally:
        del mapped
        mapping.close()


def source_device(directory: Path) -> tuple[str, str, str]:
    """Obtain the host filesystem and block device serving only the scratch directory."""
    info = subprocess.check_output(["findmnt", "-n", "-o", "SOURCE,FSTYPE", "-T", str(directory)], text=True).split()
    device, fs = Path(info[0].split("[")[0]).name, info[1]
    candidate = Path("/sys/class/block") / device
    model_file = candidate.resolve().parent / "device/model"
    return device, fs, model_file.read_text().strip() if model_file.exists() else "unavailable"


def trace_location(traces: Path, arm: str, segment: int, transfer_test: bool) -> tuple[Path, int]:
    """Resolve the original continuous trace or a prespecified second-shard episode."""
    if transfer_test:
        return traces / str((5500, 7500)[segment]) / f"{arm}.npz", 0
    name = "frequency-k8192" if arm == "os-mmap" else arm
    return traces / f"{name}.npz", segment


def run_case(arm: str, segment: int, args: argparse.Namespace) -> Record:
    """Create and remove exactly one fresh dedicated backing file in an isolated run."""
    buffered = arm == "os-mmap"
    path, offset = trace_location(args.traces, arm, segment, args.transfer)
    window = load_window(path, offset)
    with tempfile.TemporaryDirectory(dir=args.work_dir, prefix="case-") as directory:
        path = Path(directory) / "rows"
        _, fs, _ = source_device(path.parent)
        fd = open_backing(path, buffered, fs == "btrfs")
        try:
            return service(window, fd, buffered=buffered)
        finally:
            os.close(fd)


def paired_summary(rows: list[Record], arms: tuple[str, ...] = ARMS) -> dict[str, Record]:
    """Pool equal-length repeats and retain separate repeat tails for both physical windows."""
    result: dict[str, Record] = {}
    for segment in range(2):
        group = [r for r in rows if r["segment"] == segment]
        if len({r["verified_requested_state_sha256"] for r in group}) != 1:
            raise AssertionError("Policy, demand-paging or repeat changed final requested values")
        first = str(group[0]["first_batch"])
        result[first] = {}
        for arm in arms:
            cases = [r for r in group if r["arm"] == arm]
            if {r["repeat"] for r in cases} != {0, 1} or len(cases) != 2:
                raise ValueError("Both run orders are required")
            latencies = np.concatenate([r["batch_service_ms"] for r in cases])
            result[first][arm] = {
                "median_batch_ms": float(np.median(latencies)),
                "p95_batch_ms": float(np.percentile(latencies, 95)),
                "separate_p95_ms": [r["batch_service_p95_ms"] for r in cases],
                "mean_batch_ms_including_window_fsync": sum(r["window_with_fdatasync_ms"] for r in cases)
                / len(latencies),
            }
    return result


def run(args: argparse.Namespace) -> Record:
    """Run mirrored orders in fresh processes and bound the whole experiment's logical writes."""
    device, fs, model = source_device(args.work_dir)
    if not device.startswith("nvme"):
        raise ValueError("Scratch directory must be on the NVMe under test")
    total = 0
    hashes = {}
    arms = TRANSFER_ARMS if args.transfer else ARMS
    for arm in arms:
        buffered = arm == "os-mmap"
        for segment in range(2):
            path, offset = trace_location(args.traces, arm, segment, args.transfer)
            key = path.relative_to(args.traces).with_suffix("").as_posix()
            if key not in hashes:
                hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
            window = load_window(path, offset)
            # Mmap dirties each requested row; a final fdatasync writes back the dirty image.
            measured = len(set().union(*window.requests)) if buffered else sum(map(len, window.writes))
            total += 2 * (len(fixture_ids(window, buffered)) + measured) * ROW_BYTES
    if total > WRITE_LIMIT:
        raise ValueError(f"Logical setup + measured write budget exceeded: {total}")
    rows: list[Record] = []
    for repeat in range(2):
        for segment in range(2) if repeat == 0 else reversed(range(2)):
            for arm in arms if repeat == 0 else reversed(arms):
                command = [
                    sys.executable,
                    __file__,
                    "--traces",
                    str(args.traces),
                    "--work-dir",
                    str(args.work_dir),
                    "--case",
                    arm,
                    "--segment",
                    str(segment),
                ]
                if args.transfer:
                    command.append("--transfer")
                row = json.loads(subprocess.check_output(command, text=True))
                rows.append({"repeat": repeat, "segment": segment, "arm": arm, **row})
    report: Record = {
        "scope": "Full synthetic row accesses and updates on real training IDs; no decoder, optimizer math or live predictor.",
        "host_device": device,
        "filesystem": fs,
        "drive_model": model,
        "queue_depth_visible_batches": 4,
        "synchronous_io_depth": 1,
        "row_bytes": ROW_BYTES,
        "os_control": "Uncapped writable mmap; warm start includes only frequency-cache rows used in this window. "
        "MADV_RANDOM; cold pages start evicted from this temporary file with POSIX_FADV_DONTNEED. "
        "Its final fdatasync writes dirty pages; direct policies keep their hot dirty rows in RAM.",
        "write_accounting": "Logical setup + at most one final dirty image per mmap row, and all planned direct writes. "
        "Filesystem metadata, early OS writeback and controller write amplification are excluded.",
        "logical_planned_writes_bytes": total,
        "window_method": "First 24 measured batches and 24 at midpoint; two mirrored execution orders. "
        "Each child is fresh. p95 is descriptive; mmap page faults are included in row service.",
        "trace_sha256": hashes,
        "paired_summary": paired_summary(rows, arms),
        "cases": rows,
    }
    if args.transfer:
        del report["os_control"]
        report["window_method"] = "First 24 measured batches of each second-shard episode, two mirrored orders."
        summary = report["paired_summary"]
        ratios = {
            batch: {
                metric: values["cat6-k3968"][metric] / values["frequency-k4096"][metric]
                for metric in ("median_batch_ms", "p95_batch_ms")
            }
            for batch, values in summary.items()
        }
        report["criterion"] = {
            "comparison": "Cat6-3968 versus frequency-4096 in both windows; descriptive thresholds only.",
            "ratios": ratios,
            "both_median_and_p95_at_most_control": all(r <= 1 for v in ratios.values() for r in v.values()),
            "both_median_and_p95_within_five_percent": all(r <= 1.05 for v in ratios.values() for r in v.values()),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--transfer", action="store_true", help="Use frozen small-cache second-shard episodes.")
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/host-tier-io"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", choices=(*ARMS, *TRANSFER_ARMS))
    parser.add_argument("--segment", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    args.traces = args.traces or Path("artifacts/host-tier-transfer" if args.transfer else "artifacts/host-tier")
    args.output = args.output or Path(
        "reports/host-tier-transfer-io.json" if args.transfer else "reports/host-tier-io.json"
    )
    if args.case and args.case not in (TRANSFER_ARMS if args.transfer else ARMS):
        parser.error("The selected arm does not belong to this experiment")
    args.work_dir.mkdir(exist_ok=True, parents=True)
    if args.case is not None:
        sys.stdout.write(json.dumps(run_case(args.case, args.segment, args)))
        return
    result = run(args)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
