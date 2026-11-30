"""Verify placement experiment evidence with an independent, uniform synthetic trace."""

import json
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    return import_module("summarize_master_placement")


def test_window_excludes_future_batches(tmp_path: Path, audit: ModuleType) -> None:
    """A constant-token batch followed by a different token verifies the train/eval boundary."""
    blocks = np.ones((168, 4, 257), dtype=np.int32)
    blocks[24:].fill(2)
    manifest = {
        "starts": {"test_b": 357},
        "seeds": {"test_b": 42},
        "array_sha256": {"test_b_batches": audit.digest(blocks.tobytes())},
    }
    path = tmp_path / "batches.npz"
    np.savez_compressed(path, test_b_batches=blocks, manifest=json.dumps(manifest))
    metadata = audit.batch_metadata(path)
    assert (metadata["unique_requests"], metadata["first_touches"]) == (24, 1)
    assert metadata["eval_sha256"] == audit.digest(np.full((8, 4, 257), 2, dtype=np.int32).tobytes())
    assert metadata["train_sha256"] == audit.digest(np.ones((24, 4, 257), dtype=np.int32).tobytes())


@pytest.fixture
def run(audit: ModuleType) -> dict[str, Any]:
    """One cold row followed by hits, uncompressed host masters and exact compact gradients."""
    steps, body, head = audit.STEPS, audit.BODY, audit.HEAD
    host = 4 * body * 13 // 47
    muon = body + 4 * (body // 256)
    scale_bytes = 8 * (head // 256)
    return {
        "args": {"master_layers": 13, "steps": steps, "split_masters": False},
        "cache": {
            "unique_requests": 24,
            "unique_hits": 23,
            "hit_rate": 23 / 24,
            "traffic": {"weight_h2d": 8192, "weight_d2h": 0, "moment_h2d": 0, "moment_d2h": 0},
            "training_h2d_bytes": 8192,
            "training_d2h_bytes": 0,
            "initial_weight_upload_bytes": 99_000,
        },
        "host_masters": {
            "master_host_bytes": host,
            "master_weights": 91,
            "master_updates": 91 * steps,
            "master_restores": 91 * steps,
            "master_active": 0,
            "master_h2d_bytes": host * steps,
            "master_d2h_bytes": host * steps,
        },
        "stream": {
            "packed_tensors": 329 * steps,
            "fp32_tensors": 0,
            "offload_parameters": 329,
            "offload_fp32_bytes_per_step": 4 * body,
            "stored_payload_bytes": 2 * steps * body,
            "grad_h2d_bytes": 2 * steps * body,
            "grad_d2h_bytes": 2 * steps * body,
        },
        "head_audit": {
            "head_weight_elements": head,
            "head_scale_bytes": scale_bytes,
            "head_codebook_bytes": 2048,
            "head_h2d": (8 * head + scale_bytes) * steps + 2048,
            "head_d2h": (8 * head + scale_bytes) * steps,
        },
        "muon_state_bytes": muon,
        "muon_h2d": muon * (steps - 1),
        "muon_d2h": muon * steps,
    }


def test_payload_sums_only_training_transfers(audit: ModuleType, run: dict[str, Any]) -> None:
    payload = audit.transfer_payload(run, {"unique_requests": 24, "first_touches": 1})
    assert payload["both"]["input_cache"] == 8192
    assert payload["both"]["master_weights"] == 24 * 2 * 2_617_245_696
    assert payload["both"]["hidden_gradients"] == 24 * 4 * 2_365_587_456
    assert payload["both"]["total"] == sum(v for k, v in payload["both"].items() if k != "total")


def test_missing_master_transfer_fails(audit: ModuleType, run: dict[str, Any]) -> None:
    run["host_masters"]["master_d2h_bytes"] -= 1
    with pytest.raises(ValueError, match="Invalid d2h optimizer payload"):
        audit.transfer_payload(run, {"unique_requests": 24, "first_touches": 1})


def test_split_transport_includes_verification_payload(audit: ModuleType, run: dict[str, Any]) -> None:
    run["args"]["split_masters"] = True
    master = run["host_masters"]
    for k in ("master_host_bytes", "master_h2d_bytes", "master_d2h_bytes"):
        master[k] //= 2
    checks = 4 * 91 * 24
    master.update(
        master_precision_bits=32,
        master_transport_bits=16,
        master_metadata_bytes=13 * audit.BODY // 47 // 8,
        master_check_d2h_bytes=checks,
        master_init_check_d2h_bytes=0,
    )
    payload = audit.transfer_payload(run, {"unique_requests": 24, "first_touches": 1})
    assert payload["h2d"]["master_checks"] == 0
    assert payload["both"]["master_checks"] == checks
    assert payload["both"]["master_weights"] == 24 * 2_617_245_696
    master["master_check_d2h_bytes"] = 0
    with pytest.raises(ValueError, match="Invalid split master transport"):
        audit.transfer_payload(run, {"unique_requests": 24, "first_touches": 1})


def test_oom_exports_only_observed_measurements(audit: ModuleType) -> None:
    receipt = {
        "status": "cuda_oom",
        "stage": "step 2 forward/backward",
        "requested_at": "step 2 forward/backward",
        "error": "CUDA out of memory. Tried to allocate 594.00 MiB.",
        "args": {"cap_mib": 8960, "steps": 8},
        "completed_steps": 1,
        "allocated_at_failure": 100,
        "reserved_at_failure": 130,
        "observed_peak": 120,
        "host_peak_rss_kib": 512,
    }
    metrics = audit.audit_oom(receipt)
    assert metrics["requested_allocation_display"] == "594.00 MiB"
    assert metrics["failure_stage"] == receipt["stage"]
    assert metrics["observed_allocated_peak_bytes"] == 120
    assert "sampled_process_peak_bytes" not in metrics and "final_eval_nll" not in metrics
    receipt["observed_peak"] = 10
    with pytest.raises(ValueError, match="Invalid OOM allocator readings"):
        audit.audit_oom(receipt)


@pytest.mark.parametrize(("peak", "met"), [(8 * 2**30 - 1, True), (8 * 2**30, False), (None, False)])
def test_eight_gib_probe_requires_completed_run_below_limit(
    audit: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, peak: int | None, met: bool
) -> None:
    """The separate probe runs without the extensions and uses a strict process-wide threshold."""

    def load_arm(
        root: Path, args: dict[str, Any], batches: dict[str, Any], *, cap_check: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[float]]:
        monitor = {"driver": "test", "monitor_sha256": "1" * 64}
        if cap_check:
            assert args["master_layers"] in (39, 47)
            assert (args["steps"], args["cap_mib"], args["policy"], args["split_masters"]) == (
                24,
                7552,
                "learned",
                True,
            )
            if args["master_layers"] == 39 or peak is None:
                return {"status": "cuda_oom"}, {}, {}, []
            return {"status": "ok", "sampled_process_peak_bytes": peak}, {}, monitor, [10.0] * 8
        return {"status": "ok"}, {}, monitor, [10.0] * 8

    monkeypatch.setattr(audit, "batch_metadata", lambda path: {})
    monkeypatch.setattr(audit, "load_arm", load_arm)
    report = audit.summarize(tmp_path, eight_gib=True)
    assert "extensions" not in report
    assert report["eight_gib_probe"]["met_completion_and_sampled_process_peak_target"] is False
    assert report["eight_gib_probe"]["design"] == "prespecified"
    assert report["eight_gib_followup"]["met_completion_and_sampled_process_peak_target"] is met
    assert report["eight_gib_followup"]["design"] == "followup_after_39_layer_oom"


@pytest.mark.parametrize(
    "override", ["none", "train_sha256", "seed", "weights_sha256", "source_manifest_sha256", "driver", "oom"]
)
def test_replication_checks_independence_and_pairing(
    audit: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    common = {"weights_sha256": "old", "source_manifest_sha256": "source"}
    monitor = {"driver": "driver", "monitor_sha256": "monitor"}
    original = {
        "seed": 813043,
        "train_sha256": "train",
        "eval_sha256": "eval",
        "data_sha256": "archive",
        "first_train_block": 357,
        "eval_end_block_exclusive": 389,
    }
    later = {
        **original,
        "seed": 813044,
        "train_sha256": "other-train",
        "eval_sha256": "other-eval",
        "first_train_block": 615,
        "eval_end_block_exclusive": 671,
    }
    if override in ("train_sha256", "seed"):
        later[override] = original[override]

    def batches(path: Path, steps: int = 24, split: str = "test_b") -> dict[str, Any]:
        if split == "test_c":
            assert steps == 48
            return later
        return original

    def load_arm(
        root: Path, args: dict[str, Any], batch: dict[str, Any], *, cap_check: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[float]]:
        if not cap_check:
            return {"status": "ok"}, common, monitor, [10.0] * 8
        assert (args["split"], args["steps"], args["master_layers"], args["split_masters"]) == ("test_c", 48, 47, True)
        info = {**common, "weights_sha256": "old" if override == "weights_sha256" else "new"}
        if override == "source_manifest_sha256":
            info[override] = "changed"
        if override == "oom":
            return {"status": "cuda_oom"}, info, {}, []
        return (
            {"status": "ok", "sampled_process_peak_bytes": 7 * 2**30},
            info,
            {**monitor, "driver": "other-driver" if override == "driver" else monitor["driver"]},
            [],
        )

    monkeypatch.setattr(audit, "batch_metadata", batches)
    monkeypatch.setattr(audit, "load_arm", load_arm)
    if override not in ("none", "oom"):
        with pytest.raises(ValueError, match="Replication needs|Unmatched replication"):
            audit.summarize(tmp_path, replication=True)
    else:
        report = audit.summarize(tmp_path, replication=True)
        result = report["eight_gib_replication"]
        assert "eight_gib_probe" not in report
        assert result["weights_sha256"] == "new"
        assert result["met_completion_and_sampled_process_peak_target"] is (override == "none")
