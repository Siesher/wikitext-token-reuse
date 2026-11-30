"""Audit the four matched 3B placement runs and export aggregate measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import fmean, median
from typing import Any

import numpy as np

Row = dict[str, Any]
STEPS = 24
DEPTH = 47
WIDTH = 2048
CAPACITY = 2048
BODY = 12 * WIDTH**2 * DEPTH
HEAD = 151_936 * WIDTH
PARAMETERS = BODY + 2 * HEAD + DEPTH * (2 * WIDTH + 256) + WIDTH
NVML_SCOPE = "child process creation through exit; sampled Linux compute-process residency"
ARGS: Row = {
    "width": WIDTH,
    "depth": DEPTH,
    "capacity": CAPACITY,
    "split": "test_b",
    "mode": "cpu_pack_state",
    "replicate": 1130,
    "steps": STEPS,
    "cap_mib": 10496,
    "host_head": True,
    "no_cast_cache": True,
    "split_masters": False,
}


def require(condition: bool, description: str) -> None:
    """Reject inconsistent evidence before constructing a report."""
    if not condition:
        raise ValueError(description)


def digest(data: bytes) -> str:
    """Return the SHA-256 hash of the supplied bytes."""
    return hashlib.sha256(data).hexdigest()


def batch_metadata(path: Path, steps: int = STEPS, split: str = "test_b") -> Row:
    """Read the exact training and evaluation windows used by the trainer."""
    with path.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    with np.load(path, allow_pickle=False) as arrays:
        key = f"{split}_batches"
        blocks = arrays[key]
        manifest = json.loads(str(arrays["manifest"]))
        require(blocks.shape == (168, 4, 257), "Unexpected batch geometry")
        require(digest(blocks.tobytes()) == manifest["array_sha256"][key], "Window hash mismatch")
        require(0 < steps <= len(blocks) - 8, "Invalid training window length")
        train = blocks[:steps]
        inputs = train[:, :, :-1]
        return {
            "data_sha256": archive_hash,
            "train_sha256": digest(train.tobytes()),
            "eval_sha256": digest(blocks[steps : steps + 8].tobytes()),
            "seed": manifest["seeds"][split],
            "first_train_block": manifest["starts"][split],
            "eval_end_block_exclusive": manifest["starts"][split] + steps + 8,
            "unique_requests": sum(np.unique(b).size for b in inputs),
            "first_touches": np.unique(inputs).size,
        }


def transfer_payload(run: Row, batches: Row) -> dict[str, dict[str, int]]:
    """Verify training-only payload totals against full optimizer and cache update counts."""
    cache, stream, head, masters = (run[key] for key in ("cache", "stream", "head_audit", "host_masters"))
    layers = run["args"]["master_layers"]
    steps = run["args"]["steps"]
    split = run["args"]["split_masters"]
    requests, first = batches["unique_requests"], batches["first_touches"]
    hits = cache["unique_hits"]
    require(cache["unique_requests"] == requests and 0 <= hits <= requests - first, "Invalid cache requests")
    require(math.isclose(cache["hit_rate"], hits / requests), "Invalid cache hit rate")
    misses = requests - hits
    writes = misses - min(first, CAPACITY)
    row_bytes = 4 * WIDTH
    cache_counts = {
        "weight_h2d": misses * row_bytes,
        "weight_d2h": writes * row_bytes,
        "moment_h2d": 2 * (misses - first) * row_bytes,
        "moment_d2h": 2 * writes * row_bytes,
    }
    require(cache["traffic"] == cache_counts, "Invalid cache payload")
    elements = BODY // DEPTH * layers
    master_bytes = (2 if split else 4) * elements
    check_bytes = 0
    if split:
        check_bytes = 4 * 7 * layers * steps
        require(
            masters["master_precision_bits"] == 32
            and masters["master_transport_bits"] == 16
            and masters["master_metadata_bytes"] == elements // 8
            and masters["master_check_d2h_bytes"] == check_bytes
            and masters["master_init_check_d2h_bytes"] == 0,
            "Invalid split master transport",
        )
    else:
        require("master_check_d2h_bytes" not in masters, "Unexpected master verification transfers")

    require(
        masters["master_host_bytes"] == master_bytes
        and masters["master_weights"] == 7 * layers
        and masters["master_updates"] == masters["master_restores"] == steps * 7 * layers
        and masters["master_active"] == 0,
        "Incomplete master updates",
    )
    require(
        stream["packed_tensors"] + stream["fp32_tensors"] == steps * 7 * DEPTH
        and stream["offload_parameters"] == 7 * DEPTH
        and stream["offload_fp32_bytes_per_step"] == 4 * BODY
        and 2 * steps * BODY <= stream["stored_payload_bytes"] <= 4 * steps * BODY,
        "Incomplete gradient staging",
    )
    require(
        head["head_weight_elements"] == HEAD
        and head["head_scale_bytes"] == 8 * ((HEAD + 255) // 256)
        and head["head_codebook_bytes"] == 2048
        and run["muon_state_bytes"] == BODY + 4 * (BODY // 256),
        "Incomplete optimizer states",
    )
    payload: dict[str, dict[str, int]] = {}
    for direction in ("h2d", "d2h"):
        cache_bytes = cache_counts[f"weight_{direction}"] + cache_counts[f"moment_{direction}"]
        require(cache[f"training_{direction}_bytes"] == cache_bytes, "Invalid cache traffic total")
        counters = {
            "input_cache": cache_bytes,
            "hidden_gradients": stream[f"grad_{direction}_bytes"],
            "muon_momentum": run[f"muon_{direction}"],
            "output_head": head[f"head_{direction}"],
            "master_weights": masters[f"master_{direction}_bytes"],
            "master_checks": check_bytes if direction == "d2h" else 0,
        }
        require(
            counters["hidden_gradients"] == stream["stored_payload_bytes"]
            and counters["muon_momentum"] == (steps - int(direction == "h2d")) * run["muon_state_bytes"]
            and counters["master_weights"] == steps * master_bytes
            and counters["output_head"]
            == steps * (8 * HEAD + head["head_scale_bytes"])
            + (head["head_codebook_bytes"] if direction == "h2d" else 0),
            f"Invalid {direction} optimizer payload",
        )
        payload[direction] = {**counters, "total": sum(counters.values())}
    payload["both"] = {key: payload["h2d"][key] + payload["d2h"][key] for key in payload["h2d"]}
    return payload


def audit_arm(run: Row, batches: Row) -> Row:
    """Validate completed training metrics and return only aggregate public fields."""
    steps = run["args"]["steps"]
    require(run["status"] == "ok" and run["stage"] == "complete", "Incomplete trainer run")
    require(
        run["completed_steps"]
        == run["cache"]["steps"]
        == run["stream"]["steps"]
        == run["head_audit"]["head_steps"]
        == steps,
        "Incomplete optimizer step count",
    )
    require(
        0
        < run["training_peak"]
        <= run["training_reserved"]
        <= run["overall_reserved"]
        <= run["args"]["cap_mib"] * 2**20
        and max(run["initialization_peak"], run["pretraining_peak"], run["training_peak"])
        <= run["overall_peak"]
        <= run["overall_reserved"],
        "Invalid allocator peaks",
    )
    for key, size in (
        ("step_seconds", steps),
        ("train_nll", steps),
        ("global_norm", steps),
        ("initial_nll", 8),
        ("final_nll", 8),
    ):
        require(len(run[key]) == size and all(0 <= value < math.inf for value in run[key]), f"Invalid {key}")
    require(
        min(run["step_seconds"]) > 0 and math.isclose(run["median_step_s"], median(run["step_seconds"][4:])),
        "Invalid step timings",
    )
    cache = run["cache"]
    require(0 <= cache["policy_ms"] < math.inf, "Invalid prediction timing")
    return {
        "training_peak_allocated_bytes": run["training_peak"],
        "training_peak_reserved_bytes": run["training_reserved"],
        "overall_peak_allocated_bytes": run["overall_peak"],
        "overall_peak_reserved_bytes": run["overall_reserved"],
        "host_peak_rss_bytes": run["host_peak_rss_kib"] * 1024,
        "median_step_seconds_after_four_warmup_steps": run["median_step_s"],
        "mean_step_seconds_all_steps": fmean(run["step_seconds"]),
        "initial_eval_nll": fmean(run["initial_nll"]),
        "final_eval_nll": fmean(run["final_nll"]),
        "mean_train_nll": fmean(run["train_nll"]),
        "policy_ms_per_step": cache["policy_ms"] / steps,
        "cache_unique_requests": cache["unique_requests"],
        "cache_unique_hits": cache["unique_hits"],
        "cache_hit_rate": cache["hit_rate"],
        "training_payload_bytes": transfer_payload(run, batches),
    }


def audit_meter(run: Row, meter: Row, file_name: str, receipt_hash: str) -> Row:
    """Bind each process-wide NVML reading to its trainer, device and receipt."""
    require(
        meter["args"] == run["args"]
        and meter["device"]["name"] == run["gpu"]
        and meter["scope"] == NVML_SCOPE
        and meter["device"]["api"] == "nvmlDeviceGetComputeRunningProcesses_v3"
        and Path(meter["receipt"]).name == file_name
        and meter["receipt_sha256"] == receipt_hash
        and meter["trainer_sha256"] == run["sources"]["scale_stream_train.py"]
        and meter["host_peak_rss_kib"] == run["host_peak_rss_kib"] > 0,
        "NVML sidecar does not match receipt",
    )
    require(
        0 < meter["valid_samples"] <= meter["polls"]
        and meter["peak_process_vram_bytes"] > 0
        and 0 < meter["sample_interval_median_ms"] <= meter["sample_interval_max_ms"] < math.inf
        and 0
        <= meter["first_valid_s"]
        <= meter["peak_time_from_start_s"]
        <= meter["last_valid_s"]
        <= meter["elapsed_s"],
        "Invalid NVML measurement",
    )
    return {
        "sampled_process_peak_bytes": meter["peak_process_vram_bytes"],
        "nvml_samples": meter["valid_samples"],
        "nvml_median_sample_interval_ms": meter["sample_interval_median_ms"],
        "nvml_max_sample_interval_ms": meter["sample_interval_max_ms"],
    }


def audit_oom(run: Row) -> Row:
    """Expose only measurements available when the CUDA allocation failed."""
    stage, steps = run["stage"], run["completed_steps"]
    require(
        run["status"] == "cuda_oom"
        and stage == run["requested_at"]
        and stage not in ("start", "complete")
        and 0 <= steps <= run["args"]["steps"],
        "Invalid OOM status or phase",
    )
    allocated, reserved, peak = (run[key] for key in ("allocated_at_failure", "reserved_at_failure", "observed_peak"))
    require(
        0 <= allocated <= reserved <= run["args"]["cap_mib"] * 2**20
        and allocated <= peak <= run["args"]["cap_mib"] * 2**20,
        "Invalid OOM allocator readings",
    )
    match = re.fullmatch(
        r"CUDA out of memory\. Tried to allocate ([0-9]{1,12}(?:\.[0-9]{1,2})? (?:bytes|KiB|MiB|GiB))\.",
        run["error"],
    )
    if match is None:
        raise ValueError("Invalid CUDA OOM allocation message")
    return {
        "failure_stage": stage,
        "requested_allocation_display": match.group(1),
        "allocated_at_failure_bytes": allocated,
        "reserved_at_failure_bytes": reserved,
        "observed_allocated_peak_bytes": peak,
        "host_peak_rss_bytes": run["host_peak_rss_kib"] * 1024,
    }


def load_arm(
    private_root: Path, expected: Row, batches: Row, *, cap_check: bool = False
) -> tuple[Row, Row, Row, list[float]]:
    """Read one selected run, accounting for trainer-only receipts under the hard cap."""
    layers, policy = expected["master_layers"], expected["policy"]
    steps, cap, split = expected["steps"], expected["cap_mib"], expected["split_masters"]
    window = expected["split"]
    name = f"v5_w2048_d47_cpu_pack_state_{policy}2048_{window}_{steps}_{cap}_c0h1m{layers}s{int(split)}r1130.json"
    raw = (private_root / "scale_stream_runs" / name).read_bytes()
    run = json.loads(raw)
    require(run["args"] == expected, "Unexpected treatment or training arguments")
    require(
        run["parameters"] == PARAMETERS and run["muon_parameters"] == BODY and run["head_parameters"] == HEAD,
        "Model geometry mismatch",
    )
    require(
        all(run[key] == batches[key] for key in ("data_sha256", "train_sha256", "eval_sha256", "seed")),
        "Batch or seed mismatch",
    )
    sources = dict(run["sources"])
    for key, value in sources.items():
        require(re.fullmatch("[a-f0-9]{64}", value) is not None, "Invalid source fingerprint")
        if Path(key).name == key:
            require(digest((private_root / key).read_bytes()) == value, f"Source hash mismatch: {key}")
    require(re.fullmatch("[a-f0-9]{64}", run["weights_sha256"]) is not None, "Invalid initialization fingerprint")
    require(("scale_split_master.py" in sources) == split, "Split transport source mismatch")
    arm: Row = {
        "master_layers": layers,
        "policy": policy,
        "status": run["status"],
        "completed_steps": run["completed_steps"],
        "trainer_receipt_sha256": digest(raw),
    }
    if split:
        arm["split_master_source_sha256"] = sources.pop("scale_split_master.py")
    common = {
        "weights_sha256": run["weights_sha256"],
        "source_manifest_sha256": digest(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()),
        "trainer_sha256": sources["scale_stream_train.py"],
        "predictor_sha256": sources["scale_cache_frontier_model.npz"],
        "gpu": run["gpu"],
        "torch": run["torch"],
    }
    monitor_identity: Row = {}
    if cap_check and run["status"] == "cuda_oom":
        arm.update(audit_oom(run))
    else:
        arm.update(audit_arm(run, batches))
        meter_path = private_root / "scale_stream_nvml" / name
        if meter_path.is_file() or not (cap_check and layers == 13):
            monitor_bytes = meter_path.read_bytes()
            meter = json.loads(monitor_bytes)
            arm.update(audit_meter(run, meter, name, digest(raw)), nvml_receipt_sha256=digest(monitor_bytes))
            wrapper_hash = meter["wrapper_sha256"]
            require(digest((private_root / "scale_nvml_run.py").read_bytes()) == wrapper_hash, "NVML wrapper mismatch")
            monitor_identity = {
                "uuid": meter["device"]["uuid"],
                "driver": meter["device"]["driver"],
                "monitor_sha256": wrapper_hash,
            }
    return arm, common, monitor_identity, run.get("initial_nll", [])


def initial_nll_distance(trajectories: list[list[float]]) -> int | None:
    """Check the same eight held-out batches across arms within one window length."""
    available = [values for values in trajectories if values]
    if not available:
        return None
    require(all(len(v) == 8 and all(0 <= n < math.inf for n in v) for v in available), "Invalid initial NLL vector")
    losses = np.asarray(available, dtype=np.float32).view(np.int32).astype(np.int64)
    distance = int(max(np.ptp(losses, axis=0).tolist()))
    require(distance <= 8, "Initial held-out NLLs differ by over 8 FP32 ULPs")
    return distance


def eight_gib_metrics(arm: Row, args: Row, design: str) -> Row:
    """Apply the same success criterion to development and replication runs."""
    limit = 8 * 2**30
    return {
        **arm,
        "design": design,
        "split_masters": True,
        "allocator_cap_mib": args["cap_mib"],
        "requested_steps": args["steps"],
        "process_peak_limit_bytes": limit,
        "met_completion_and_sampled_process_peak_target": arm["status"] == "ok"
        and arm["sampled_process_peak_bytes"] < limit,
    }


def summarize(private_root: Path, extensions: bool = False, eight_gib: bool = False, replication: bool = False) -> Row:
    """Validate the matched experiment and optional split transport and hard memory cap."""
    data_path = private_root / "scale_stream_batches.npz"
    batches = batch_metadata(data_path)
    main_args = [
        {**ARGS, "policy": policy, "master_layers": layers} for layers in (13, 26) for policy in ("rule", "learned")
    ]
    main = [load_arm(private_root, args, batches) for args in main_args]
    _, common, monitor, _ = main[0]
    require(all(info == common and meter == monitor for _, info, meter, _ in main), "Unmatched main runs")
    report: Row = {
        "parameters": PARAMETERS,
        "fixed_arguments": ARGS,
        "train_target_tokens": STEPS * 1024,
        "eval_target_tokens": 8192,
        **batches,
        **common,
        "driver": monitor["driver"],
        "monitor_sha256": monitor["monitor_sha256"],
        "max_initial_eval_nll_distance_fp32_ulps": initial_nll_distance([v for _, _, _, v in main]),
        "process_peak_scope": NVML_SCOPE,
        "payload_scope": "Training tensor payload. Excludes initialization, evaluation, indices and final cache drain.",
        "arms": [arm for arm, _, _, _ in main],
    }
    if extensions:
        split_args = {**ARGS, "policy": "learned", "master_layers": 26, "split_masters": True}
        split_arm, info, meter, initial = load_arm(private_root, split_args, batches)
        require(info == common and meter == monitor, "Unmatched split transport run")
        split_arm["split_masters"] = True
        split_arm["max_initial_eval_nll_distance_fp32_ulps"] = initial_nll_distance(
            [initial, *[v for _, _, _, v in main]]
        )
        cap_steps = 8
        cap_mib = 8960
        short = batch_metadata(data_path, steps=cap_steps)
        cap_results = []
        for layers in (13, 26):
            args = {**ARGS, "policy": "rule", "master_layers": layers, "steps": cap_steps, "cap_mib": cap_mib}
            arm, info, meter, initial = load_arm(private_root, args, short, cap_check=True)
            require(info == common and (not meter or meter == monitor), "Unmatched hard-cap run")
            cap_results.append((arm, initial))
        report["extensions"] = {
            "split_transport": split_arm,
            "allocator_cap_mib": cap_mib,
            "allocator_cap_steps": cap_steps,
            "allocator_cap_window": short,
            "max_cap_initial_nll_distance_fp32_ulps": initial_nll_distance([v for _, v in cap_results]),
            "allocator_cap": [arm for arm, _ in cap_results],
        }
    if eight_gib:
        for layers, key, design in (
            (39, "eight_gib_probe", "prespecified"),
            (47, "eight_gib_followup", "followup_after_39_layer_oom"),
        ):
            probe_args = {**ARGS, "policy": "learned", "master_layers": layers, "split_masters": True, "cap_mib": 7552}
            arm, info, meter, initial = load_arm(private_root, probe_args, batches, cap_check=True)
            require(info == common and (arm["status"] == "cuda_oom" or meter == monitor), "Unmatched 8 GiB probe")
            report[key] = eight_gib_metrics(arm, probe_args, design)
            report[key]["max_initial_eval_nll_distance_fp32_ulps"] = (
                initial_nll_distance([initial, *[v for _, _, _, v in main]]) if initial else None
            )
    if replication:
        args = {
            **ARGS,
            "policy": "learned",
            "master_layers": 47,
            "split_masters": True,
            "cap_mib": 7552,
            "split": "test_c",
            "steps": 48,
        }
        window = batch_metadata(data_path, steps=args["steps"], split=args["split"])
        require(
            window["data_sha256"] == batches["data_sha256"]
            and batches["seed"] != window["seed"] == 813044
            and window["train_sha256"] != batches["train_sha256"]
            and window["eval_sha256"] != batches["eval_sha256"]
            and batches["eval_end_block_exclusive"] <= window["first_train_block"],
            "Replication needs an independent seed and disjoint windows from the same archive",
        )
        arm, info, meter, _ = load_arm(private_root, args, window, cap_check=True)
        require(
            info["weights_sha256"] != common["weights_sha256"]
            and {**info, "weights_sha256": common["weights_sha256"]} == common
            and (arm["status"] == "cuda_oom" or meter == monitor),
            "Unmatched replication sources, hardware or initialization",
        )
        report["eight_gib_replication"] = {
            **eight_gib_metrics(arm, args, "independent_window_and_initialization"),
            "split": args["split"],
            "train_target_tokens_requested": args["steps"] * 1024,
            "eval_target_tokens_per_evaluation": 8192,
            "window": window,
            "weights_sha256": info["weights_sha256"],
        }
    return report


def main() -> None:
    """Write the aggregate report after successful validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extensions", action="store_true", help="Also audit split transport and the 8960 MiB cap.")
    parser.add_argument(
        "--eight-gib", action="store_true", help="Also audit the 39-layer 8 GiB probe and its 47-layer follow-up."
    )
    parser.add_argument(
        "--replication", action="store_true", help="Also audit the fixed 47-layer setup on independent test C."
    )
    args = parser.parse_args()
    content = (
        json.dumps(
            summarize(
                args.private_root, extensions=args.extensions, eight_gib=args.eight_gib, replication=args.replication
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    args.output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
