"""Export a compact public benchmark from measured, aligned validation scores and cache receipts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score

from .data import DATA_REVISION, PARQUET_SHA, file_sha
from .models import METHODS

Record = dict[str, Any]
Array = NDArray[Any]
BUDGET_KEYS = (
    "capacity_rows",
    "row_bytes",
    "persistent_budget_bytes",
    "warmup_batches",
    "measured_batches",
    "first_measured_batch",
    "stop_batch_exclusive",
)
COUNTER_KEYS = (
    "requests",
    "hits",
    "misses",
    "cold_misses",
    "h2d_rows",
    "d2h_rows",
    "h2d_bytes",
    "d2h_bytes",
    "traffic_bytes",
)


def _ap(labels: Array, scores: Array) -> float | None:
    return float(average_precision_score(labels, scores)) if labels.any() else None


def _checked_counts(row: Record, row_bytes: int) -> Record:
    counts = {k: row[k] for k in COUNTER_KEYS}
    if any(type(v) is not int or v < 0 for v in counts.values()) or counts["requests"] == 0:
        raise ValueError("Expected nonnegative cache counters and at least one request")
    if (
        row["hits"] + row["misses"] != row["requests"]
        or row["h2d_rows"] + row["cold_misses"] != row["misses"]
        or row["h2d_rows"] * row_bytes != row["h2d_bytes"]
        or row["d2h_rows"] * row_bytes != row["d2h_bytes"]
        or row["h2d_bytes"] + row["d2h_bytes"] != row["traffic_bytes"]
        or not math.isclose(row["hit_rate"], row["hits"] / row["requests"])
    ):
        raise ValueError("Inconsistent cache hit or byte accounting")
    return {**counts, "hit_rate": row["hit_rate"]}


def _verify_replay(row: Record, budget: Record, batches: Array) -> Record:
    if {k: row[k] for k in BUDGET_KEYS} != budget:
        raise ValueError("Compared policies must share the same budget and measured interval")
    totals = _checked_counts(row, budget["row_bytes"])
    next_batch = budget["first_measured_batch"]
    summed = dict.fromkeys(COUNTER_KEYS, 0)
    for block in row["blocks"]:
        end = block["stop_batch_exclusive"]
        start, stop = np.searchsorted(batches, [next_batch, end])
        if block["first_batch"] != next_batch or end <= next_batch or stop - start != block["requests"]:
            raise ValueError("Cache block does not match the validation batch range")
        _checked_counts(block, budget["row_bytes"])
        for key in COUNTER_KEYS:
            summed[key] += block[key]
        next_batch = end
    if next_batch != budget["stop_batch_exclusive"] or any(summed[k] != row[k] for k in COUNTER_KEYS):
        raise ValueError("Replay blocks do not reconstruct the complete measured run")
    return totals


def _shape_blocks(labels: Array, batches: Array, scores: dict[str, Array], replay: Record) -> Record:
    """Measure AP and traffic on common adjacent time blocks from the continuously warmed cache."""
    control = replay["cat6"]["blocks"]
    candidate = replay["cat_shape"]["blocks"]
    edges = [(b["first_batch"], b["stop_batch_exclusive"]) for b in control]
    if edges != [(b["first_batch"], b["stop_batch_exclusive"]) for b in candidate]:
        raise ValueError("Cache methods have different chronological block boundaries")
    result = []
    for group in np.array_split(np.arange(len(edges)), min(8, len(edges))):
        lo, hi = int(group[0]), int(group[-1]) + 1
        first, stop = edges[lo][0], edges[hi - 1][1]
        a, b = np.searchsorted(batches, [first, stop])
        y = labels[a:b]
        ap6, shape = (_ap(y, scores[k][a:b]) for k in ("cat6", "cat_shape"))
        base_bytes, shape_bytes = (sum(bl["traffic_bytes"] for bl in blocks[lo:hi]) for blocks in (control, candidate))
        result.append(
            {
                "first_batch": first,
                "stop_batch_exclusive": stop,
                "observations": len(y),
                "positives": int(y.sum()),
                "cat6_ap": ap6,
                "cat_shape_ap": shape,
                "ap_delta": shape - ap6 if ap6 is not None and shape is not None else None,
                "cat6_traffic_bytes": base_bytes,
                "cat_shape_traffic_bytes": shape_bytes,
                "traffic_delta_bytes": shape_bytes - base_bytes,
            }
        )
    return {
        "reference": "cat6",
        "candidate": "cat_shape",
        "block_count": len(result),
        "scope": "Adjacent chronological groups after cache warmup; cache state continues across boundaries. "
        "Neighboring targets can overlap. The blocks describe temporal variation.",
        "blocks_with_higher_ap": sum(b["ap_delta"] is not None and b["ap_delta"] > 0 for b in result),
        "blocks_with_lower_traffic": sum(b["traffic_delta_bytes"] < 0 for b in result),
        "blocks": result,
    }


def build_report(data: Path, scores_dir: Path, cache_file: Path) -> Record:
    """Join data, score and cache receipts and verify their hashes, counts, AP and chronological alignment."""
    manifest_file = data / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    cache = json.loads(cache_file.read_text(encoding="utf-8"))
    manifest_sha = file_sha(manifest_file)
    if cache["data_manifest_sha256"] != manifest_sha:
        raise ValueError("Cache replay refers to a different data manifest")
    arrays = manifest["array_sha256"]
    needed = {"valid_y.npy", "valid_batch.npy", "valid_token.npy"} | set(cache["input_sha256"])
    if not needed <= {"valid_y.npy", "valid_batch.npy", "valid_token.npy", "known_before.npy", "valid_x.npy"}:
        raise ValueError("Unexpected replay input name")
    for name in needed:
        if file_sha(data / name) != arrays[name] or cache["input_sha256"].get(name, arrays[name]) != arrays[name]:
            raise ValueError(f"Validation input digest mismatch: {name}")
    labels, batches = (np.load(data / f"valid_{k}.npy", mmap_mode="r", allow_pickle=False) for k in ("y", "batch"))
    split = manifest["splits"]["valid"]
    if not len(labels) or labels.shape != batches.shape or (batches[1:] < batches[:-1]).any():
        raise ValueError("Expected aligned chronological validation arrays")
    if (len(labels), int(labels.sum()), int(batches[0]), int(batches[-1]) + 1) != (
        split["rows"],
        split["positives"],
        split["start_batch"],
        split["stop_batch_exclusive"],
    ):
        raise ValueError("Validation arrays disagree with their split manifest")
    replay = cache["methods"]
    if not replay or not set(replay) <= {*METHODS, "lru"}:
        raise ValueError("Expected cache results for recognized methods")
    head = next(iter(replay.values()))
    budget = {k: head[k] for k in BUDGET_KEYS}
    if (
        budget["capacity_rows"] * budget["row_bytes"] != budget["persistent_budget_bytes"]
        or budget["first_measured_batch"] != split["start_batch"] + budget["warmup_batches"]
        or budget["stop_batch_exclusive"] != split["stop_batch_exclusive"]
        or budget["measured_batches"] != budget["stop_batch_exclusive"] - budget["first_measured_batch"]
    ):
        raise ValueError("Invalid cache budget or warmup interval")
    methods: Record = {}
    shape_scores = {}
    align = {key: arrays[key] for key in ("valid_batch.npy", "valid_token.npy")}
    for name, cached in replay.items():
        counters = _verify_replay(cached, budget, batches)
        if name == "lru":
            methods[name] = {"role": "cache_only", "ap": None, "prediction_timing": None, "cache": counters}
            continue
        meta = json.loads((scores_dir / f"{name}.json").read_text(encoding="utf-8"))
        path = scores_dir / f"{name}_scores.npy"
        checksum = file_sha(path)
        if (
            checksum != cached["score_sha256"]
            or checksum != meta["score_sha256"]
            or name != meta["method"]
            or meta["data_manifest_sha256"] != manifest_sha
            or meta["alignment_sha256"] != align
            or cached["prediction_timing"] != meta["prediction_timing"]
        ):
            raise ValueError(f"Inconsistent model, score or cache provenance: {name}")
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if values.shape != labels.shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid aligned score array: {name}")
        ap = _ap(labels, values)
        if (ap is None) != (meta["ap"] is None) or (ap is not None and not math.isclose(ap, meta["ap"], abs_tol=1e-12)):
            raise ValueError(f"Could not reproduce AP: {name}")
        methods[name] = {
            "role": meta["score_type"],
            "ap": ap,
            "seed": meta["seed"],
            "fit_seconds": meta["fit_seconds"],
            "parameters": meta["parameters"],
            "prediction_timing": meta["prediction_timing"],
            "numpy": meta["numpy"],
            "scikit_learn": meta["scikit_learn"],
            "score_sha256": checksum,
            "cache": counters,
        }
        if name in ("cat6", "cat_shape"):
            shape_scores[name] = values
    provenance = manifest["provenance"]
    official = manifest["request"]["source_sha256"][0] == PARQUET_SHA
    return {
        "schema_version": 1,
        "dataset": {
            "source": "Salesforce/wikitext" if official else "custom parquet",
            "config": "wikitext-103-raw-v1" if official else None,
            "source_revision": DATA_REVISION if official else None,
            "tokenizer": "Qwen/Qwen2-0.5B",
            "manifest_sha256": manifest_sha,
            "request": manifest["request"],
            "splits": manifest["splits"],
            **{
                k: provenance[k]
                for k in (
                    "tokenizer_revision",
                    "full_stream_int32_sha256",
                    "full_batches",
                    "discarded_tail_tokens",
                    "token_count",
                    "features",
                )
            },
        },
        "evaluation": {
            "metric": "sklearn average_precision_score (non-interpolated PR-AUC)",
            "ap_scope": "All eligible validation observations including cache warmup.",
            "positive_rate": float(labels.mean()),
        },
        "cache_report_sha256": file_sha(cache_file),
        "cache_protocol": cache["protocol"],
        "cache_budget": budget,
        "models": methods,
        "shape_comparison": _shape_blocks(labels, batches, shape_scores, replay) if len(shape_scores) == 2 else None,
    }


def main() -> None:
    """Write a checked, portable benchmark summary."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--scores", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = build_report(args.data, args.scores, args.cache)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", dir=args.output.parent, encoding="utf-8", delete=False) as out:
        out.write(payload)
    Path(out.name).replace(args.output)


if __name__ == "__main__":
    main()
