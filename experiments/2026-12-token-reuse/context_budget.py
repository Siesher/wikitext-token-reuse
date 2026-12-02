"""Calibrate one smaller cache capacity on early episodes and audit it on later episodes."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from catboost import CatBoostClassifier
from cold_start import estimate_prior
from context_data import ROOT, TOTAL, WARMUP, Episode, _digest, _episode, make_rows, train_episodes, transfer_episodes
from context_metrics import replay
from context_study import HERE, NAMES, PARAMS
from threadpoolctl import threadpool_limits

from token_reuse.data import Array, file_sha
from token_reuse.return_history_study import build_streams

GRID = (1843, 1872, 1904, 1936, 1968, 2000, 2032, 2048)
CALIBRATION = (0, 5000, 10000)
BASE_K = 2048
WIDTH = 896
ROW_BYTES = 2 * WIDTH * 4
Record = dict[str, Any]
LOG = logging.getLogger(__name__)


def _features(rows: dict[str, Array], prior: Array) -> Array:
    """Recreate the exact fifteen numeric inputs from the main study in their original order."""
    return np.asfortranarray(np.column_stack((rows["article_x"], prior[rows["token"]])), dtype=np.float32)


def _train(tokens: Array, headings: Array, prior: Array) -> CatBoostClassifier:
    parts, labels = [], []
    for episode in train_episodes(tokens, headings):
        rows = make_rows(episode)
        mask = rows["batch"] >= WARMUP
        parts.append(_features(rows, prior)[mask])
        labels.append(rows["y"][mask])
    model = CatBoostClassifier(**PARAMS)
    model.fit(np.asfortranarray(np.concatenate(parts)), np.concatenate(labels))
    return model


def _replay(episode: Episode, model: CatBoostClassifier, prior: Array, capacities: tuple[int, ...]) -> Record:
    rows = make_rows(episode)
    batch, token = rows["batch"], rows["token"]
    scores = model.predict_proba(_features(rows, prior), thread_count=1)[:, 1]

    def counters(priority: Array, capacity: int) -> Record:
        detail = replay(batch, token, priority, priority, warmup=WARMUP, capacity=capacity, width=WIDTH)
        return {key: detail[key] for key in ("requests", "hits", "h2d_bytes", "d2h_bytes", "traffic_bytes")}

    return {
        "name": episode.name,
        **episode.meta,
        "static_prior_2048": counters(prior[token], BASE_K),
        "history_prior": {str(capacity): counters(scores, capacity) for capacity in capacities},
    }


def _choose(calibration: list[Record]) -> tuple[int, bool]:
    """Select the smallest single grid point satisfying every calibration episode."""
    passing = [
        k
        for k in GRID
        if all(
            r["history_prior"][str(k)]["traffic_bytes"] <= r["static_prior_2048"]["traffic_bytes"] for r in calibration
        )
    ]
    return (min(passing), True) if passing else (BASE_K, False)


def run(cache: Path, arrays: Path | None, main_result: Path) -> Record:
    """Lock the capacity before replaying later windows; independently check the main-run counters."""
    if arrays is None:
        LOG.info("Encoding benchmark training and calibration streams")
        streams = build_streams(cache)
    else:
        streams = {
            shard: (
                np.load(arrays / f"{shard}-tokens.npy", mmap_mode="r"),
                np.load(arrays / f"{shard}-headings.npy", mmap_mode="r"),
            )
            for shard in ("primary", "transfer")
        }
    known = json.loads((ROOT / "reports" / "article-model-selection.json").read_text())
    for shard, (tokens, headings) in streams.items():
        if _digest(tokens) != known["tokens_sha256"][shard] or _digest(headings) != known["headings_sha256"][shard]:
            raise ValueError(f"{shard} stream differs from the original project")
    primary = streams["primary"]
    prior = estimate_prior(primary[0])
    LOG.info("Fitting only the 15-feature history_prior model")
    model = _train(primary[0], primary[1], prior)
    calibration = []
    transfer_tokens, transfer_headings = streams["transfer"]
    for start in CALIBRATION:
        episode = _episode(
            f"calibration_{start}",
            transfer_tokens,
            transfer_headings,
            start,
            {"source_batches_half_open": [start, start + TOTAL]},
        )
        calibration.append(_replay(episode, model, prior, GRID))
    chosen, passed = _choose(calibration)
    LOG.info("Calibration finished: selected K=%d, passed all three=%s", chosen, passed)
    published = {entry["name"]: entry for entry in json.loads(main_result.read_text())["episodes"]}
    heldout = []
    for episode in transfer_episodes(cache):
        entry = _replay(episode, model, prior, tuple(dict.fromkeys((chosen, BASE_K))))
        reference = published[entry["name"]]
        if (
            reference["tokens_sha256"] != entry["tokens_sha256"]
            or reference["headings_sha256"] != entry["headings_sha256"]
        ):
            raise ValueError(f"{episode.name} test trace differs from the main study")
        for name, calculated in [
            ("history_prior", entry["history_prior"][str(BASE_K)]),
            ("static_prior", entry["static_prior_2048"]),
        ]:
            expected = reference["metrics"][name]["cache"][str(BASE_K)]
            if any(expected[k] != actual for k, actual in calculated.items()):
                raise ValueError(f"{episode.name} {name} reproduced different K=2048 counters")
        actual = entry["history_prior"][str(chosen)]["traffic_bytes"]
        control = entry["static_prior_2048"]["traffic_bytes"]
        entry["selected_minus_control_bytes"] = actual - control
        entry["selected_no_more_traffic"] = actual <= control
        heldout.append(entry)
    total_ml = sum(e["history_prior"][str(chosen)]["traffic_bytes"] for e in heldout)
    total_control = sum(e["static_prior_2048"]["traffic_bytes"] for e in heldout)
    return {
        "protocol": {
            "model": "history_prior",
            "features": NAMES[:15],
            "catboost": PARAMS,
            "capacity_grid": GRID,
            "calibration_rule": "Smallest K with traffic <= static_prior@2048 on every calibration episode; fallback 2048",
            "heldout_status": "Exploratory; endpoints K=1843 and K=2048 evaluated previously",
            "main_result_sha256": file_sha(main_result),
            "warmup_batches": WARMUP,
            "embedding_width": WIDTH,
            "row_bytes": ROW_BYTES,
        },
        "calibration": calibration,
        "selected_k": chosen,
        "all_calibration_pass": passed,
        "heldout": heldout,
        "summary": {
            "static_prior_budget_bytes": BASE_K * ROW_BYTES,
            "history_prior_budget_bytes": chosen * ROW_BYTES,
            "saved_persistent_moment_bytes": (BASE_K - chosen) * ROW_BYTES,
            "saved_persistent_moment_mib": (BASE_K - chosen) * ROW_BYTES / 2**20,
            "static_prior_traffic_bytes": total_control,
            "history_prior_traffic_bytes": total_ml,
            "traffic_change_percent": 100 * (total_ml / total_control - 1),
            "heldout_without_increase": sum(e["selected_no_more_traffic"] for e in heldout),
        },
    }


def main() -> None:
    """Execute the exploratory capacity comparison from verified local sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument("--arrays", type=Path)
    parser.add_argument("--main-result", type=Path, default=HERE / "context_study.json")
    parser.add_argument("--output", type=Path, default=HERE / "context_budget.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=1):
        result = run(args.cache, args.arrays, args.main_result)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
