"""Evaluate frozen recurrence classifiers for rare tokens on a continuation of WikiText shard two.

Run from the repository root with the locked dependencies:

    uv run --frozen python -m token_reuse.data --output artifacts/data
    uv run --frozen python -m token_reuse.models --data artifacts/data --output artifacts/models --methods logistic cat6
    uv run --frozen python tools/evaluate_rare_transfer.py --output reports/rare-token-transfer.json

The final command downloads the pinned second training shard and Qwen2 tokenizer if missing.
Use --prefix artifacts/queue-timing/fresh_tokens.npy to reuse the verified 95,000-row prefix.
Without that flag the script recreates the same prefix from the raw parquet.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from token_reuse.continuation import evaluation_rows
from token_reuse.data import TOKENIZER_SHA, TOKENIZER_URL, Array, asset, file_sha, read_rows
from token_reuse.documents import encode_document_rows
from token_reuse.models import RULES, _log_input, _rule
from token_reuse.queue_study import SECOND_SHA, SECOND_URL, _write_json
from token_reuse.rare_spelling import evaluate_rare_spelling

START, STOP, HORIZON, BATCH, BLOCK = 9900, 11900, 100, 1024, 200
PREFIX_ROWS, TOTAL_ROWS = 95_000, 120_000
PREFIX_TOKENS = 10_087_081
PREFIX_DIGEST = "eaeaf5ae17ce08fd0b3c46966c656e58176c8d0fed895d9b720e1da76b74c0bc"


def build_stream(cache: Path, prefix_file: Path | None) -> tuple[Array, dict[str, Any]]:
    """Recreate the registered prefix and append the new rows at an explicit tokenizer chunk boundary."""
    shard = asset(cache, "train-second.parquet", SECOND_URL, SECOND_SHA)
    tokenizer = asset(cache, "qwen2-tokenizer.json", TOKENIZER_URL, TOKENIZER_SHA)
    rows, counts = read_rows([shard], TOTAL_ROWS)
    if prefix_file is None:
        prefix, _ = encode_document_rows(rows[:PREFIX_ROWS], tokenizer, chunk_breaks=(55_000, 80_000))
    else:
        prefix = np.load(prefix_file, mmap_mode="r", allow_pickle=False)
    if prefix.shape != (PREFIX_TOKENS,) or prefix.dtype != np.dtype("<i4"):
        raise ValueError("Unexpected archived prefix shape or dtype")
    if hashlib.sha256(memoryview(prefix)).hexdigest() != PREFIX_DIGEST:
        raise ValueError("Prefix differs from the original 95,000-row tokenization")
    suffix, _ = encode_document_rows(rows[PREFIX_ROWS:], tokenizer, chunk_breaks=())
    stream = np.concatenate((prefix, suffix))
    if START * BATCH < len(prefix) or (STOP + HORIZON) * BATCH > len(stream):
        raise ValueError("Evaluation must be after the archived prefix and have a complete label horizon")
    return stream, {
        "parquet_url": SECOND_URL,
        "parquet_sha256": SECOND_SHA,
        "tokenizer_url": TOKENIZER_URL,
        "tokenizer_sha256": TOKENIZER_SHA,
        "nonblank_rows": TOTAL_ROWS,
        "source_row_counts": counts,
        "prefix_nonblank_rows": PREFIX_ROWS,
        "prefix_token_count": PREFIX_TOKENS,
        "suffix_nonblank_rows": TOTAL_ROWS - PREFIX_ROWS,
        "suffix_first_nonblank_row_one_based": PREFIX_ROWS + 1,
        "encoding_chunk_rows": 2048,
        "encoding_chunk_breaks_after_nonblank_rows": [55_000, 80_000, 95_000],
        "prefix_int32_sha256": PREFIX_DIGEST,
        "stream_int32_sha256": hashlib.sha256(memoryview(stream)).hexdigest(),
        "tokens": len(stream),
        "full_batches": len(stream) // BATCH,
    }


def summarize(y: Array, batch: Array, scores: dict[str, Array], mask: Array) -> dict[str, Any]:
    """Measure both ranking directions and blockwise CatBoost gains over the strongest simple rule."""
    target = y[mask]
    ap = {name: float(average_precision_score(target, s[mask])) for name, s in scores.items()}
    blocks = []
    for lower in range(START, STOP, BLOCK):
        selected = mask & (batch >= lower) & (batch < lower + BLOCK)
        ranks = {k: float(average_precision_score(y[selected], scores[k][selected])) for k in (*RULES, "cat6")}
        best = max(RULES, key=ranks.__getitem__)
        blocks.append(
            {
                "start_batch": lower,
                "observations": int(selected.sum()),
                "positive_observations": int(y[selected].sum()),
                "best_simple_rule": best,
                "cat6_minus_best_simple_rule_ap": ranks["cat6"] - ranks[best],
            }
        )
    best = max(RULES, key=ap.__getitem__)
    return {
        "observations": len(target),
        "positive_observations": int(target.sum()),
        "positive_rate": float(target.mean()),
        "return_ap": ap,
        "no_return_ap": {k: float(average_precision_score(1 - target, -s[mask])) for k, s in scores.items()},
        "mean_predicted_return_probability": {k: float(scores[k][mask].mean()) for k in ("logistic", "cat6")},
        "best_simple_rule": best,
        "cat6_minus_best_simple_rule_ap": ap["cat6"] - ap[best],
        "blocks": blocks,
    }


def run(cache: Path, models: Path, data: Path, prefix: Path | None) -> dict[str, Any]:
    """Evaluate the frozen controls and fit the prespecified spelling ablation solely on shard one."""
    stream, source = build_stream(cache, prefix)
    rows = evaluation_rows(stream, START, STOP, batch_size=BATCH, horizon=HORIZON)
    x, y, batch = rows["x"], rows["y"], rows["batch"]
    # The simple rules read only x and the batch index. They do not consume the 100-bin history.
    scores = {name: _rule(name, x, np.empty(0), batch) for name in RULES}
    logistic_file, cat_file = models / "logistic.joblib", models / "cat6.cbm"
    with threadpool_limits(1):
        scores["logistic"] = joblib.load(logistic_file).predict_proba(_log_input(x))[:, 1]
        model = CatBoostClassifier()
        model.load_model(str(cat_file))
        scores["cat6"] = model.predict_proba(x, thread_count=1)[:, 1]
    total = x[:, 3]
    groups = {
        "all": total >= 1,
        "first_singleton": total == 1,
        "total_2_to_10": (total >= 2) & (total <= 10),
        "total_11_to_100": (total >= 11) & (total <= 100),
        "total_over_100": total > 100,
    }
    if not (x[groups["first_singleton"], :4] == 1).all() or not np.isnan(x[groups["first_singleton"], 4:]).all():
        raise ValueError("First singletons must share one feature vector with two missing gaps")
    if not all(np.isfinite(s).all() for s in scores.values()) or not np.all(groups["all"]):
        raise ValueError("Nonfinite score or nonpositive cumulative count")
    return {
        "command": "uv run --frozen python tools/evaluate_rare_transfer.py --output reports/rare-token-transfer.json",
        "source": source,
        "weights_sha256": {p.name: file_sha(p) for p in (logistic_file, cat_file)},
        "spelling_train_array_sha256": {
            f"train_{key}.npy": file_sha(data / f"train_{key}.npy") for key in ("x", "token", "batch", "y")
        },
        "environment": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("catboost", "joblib", "numpy", "pyarrow", "scikit-learn", "tokenizers")},
        },
        "protocol": {
            "training": "Frozen logistic and CatBoost6 weights from the early part of shard one, seed 42.",
            "start_batch": START,
            "stop_batch_exclusive": STOP,
            "numbering": "Zero-based from the start of shard two; cumulative counts include the prefix.",
            "tokens_per_batch": BATCH,
            "target": "At least one occurrence in batches t+1 through t+100 inclusive.",
            "horizon": HORIZON,
            "observation": "One unique input token ID in the current batch.",
            "bins": "Disjoint bins of cumulative occurrences through the current batch, including repeated positions.",
            "first_singleton": "First appearance on this shard, exactly one occurrence in the current batch.",
            "metrics": "Non-interpolated average precision. For no-return AP, invert the label and negate the score.",
            "simple_rules": {
                "frequency": "Cumulative count / (batch index + 1).",
                "freq100": "Count in the last 100 batches including this batch.",
                "recency": "Negative gap to the previous distinct batch, first appearances are ranked last.",
            },
            "blocks": "Ten consecutive 200-batch blocks; adjacent 100-batch target windows overlap.",
            "scope": "A transfer check on another training shard, evaluated after defining bins on the primary holdout.",
            "paired_rare_spelling": (
                "Two CatBoost models trained only on first-shard training rows with 1 to 10 cumulative occurrences. "
                "Both receive the six counts/gaps; the second adds nine properties of the current decoded token. "
                "The hyperparameters, evaluation interval and cohorts were fixed before this transfer check."
            ),
        },
        "groups": {name: summarize(y, batch, scores, mask) for name, mask in groups.items()},
        "paired_rare_spelling": evaluate_rare_spelling(data, cache / "qwen2-tokenizer.json", rows, scores["cat6"]),
    }


def main() -> None:
    """Parse input locations and save a reproducible UTF-8 JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--data", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--output", type=Path, default=Path("reports/rare-token-transfer.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _write_json(args.output, run(args.cache, args.models, args.data, args.prefix))
    logging.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
