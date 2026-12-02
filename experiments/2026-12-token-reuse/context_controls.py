"""Post-study ablation of reference frequency and the original six history features."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from catboost import CatBoostClassifier
from cold_start import PREFIX_BATCHES, estimate_prior
from context_data import WARMUP, Episode, load_reference, make_rows, train_episodes, transfer_episodes
from context_metrics import matched_concordance, paired_block_ap, replay, score_slices
from context_study import HERE, PARAMS
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

from token_reuse.article_study import BATCH_SIZE, HORIZON
from token_reuse.data import FEATURES, Array, file_sha
from token_reuse.dispersion import COLUMN_NAMES

LOG = logging.getLogger(__name__)
Record = dict[str, Any]
CB7_COLUMNS = (*range(6), 14)
CB9_COLUMNS = (*range(8), 14)


def _design(ep: Episode, prior: Array) -> tuple[dict[str, Array], Array]:
    """Make one training or evaluation matrix with the same empty local history."""
    rows = make_rows(ep)
    x = np.asfortranarray(np.column_stack((rows["article_x"], prior[rows["token"]])), dtype=np.float32)
    return rows, x


def _log_features(x: Array) -> Array:
    """Map all seven inputs monotonically, retaining a distinct missing-gap sentinel."""
    out = x.astype(np.float64)
    out[:, -1] = np.rint(out[:, -1] * PREFIX_BATCHES)
    out = np.log1p(out)
    out[:, 4:6] = np.nan_to_num(out[:, 4:6], nan=-1.0)
    return out


def _pair(
    ep: Episode, rows: dict[str, Array], prior: Array, score: Array, score15: Array, tokenizer: Tokenizer
) -> Record | None:
    """Take the first qualifying word-piece pair by token IDs, independent of scores."""
    ids = rows["token"]
    eligible = np.flatnonzero((rows["batch"] == WARMUP) & (rows["x"][:, 3] <= 10))
    decoded = {i: tokenizer.decode([int(ids[i])], skip_special_tokens=False).strip() for i in eligible}
    words = [i for i in eligible if decoded[i].isascii() and decoded[i].isalpha() and len(decoded[i]) >= 3]
    reference = np.rint(prior[ids] * PREFIX_BATCHES).astype(int)
    for offset, i in enumerate(words):
        for j in words[offset + 1 :]:
            if (
                decoded[i].casefold() == decoded[j].casefold()
                or rows["y"][i] == rows["y"][j]
                or reference[i] != reference[j]
                or rows["x"][i, 2] != rows["x"][j, 2]
            ):
                continue
            forward = ep.tokens.reshape(-1, BATCH_SIZE)[WARMUP + 1 : WARMUP + HORIZON + 1]
            observations = []
            for idx in (i, j):
                hits = np.flatnonzero(np.any(forward == ids[idx], axis=1))
                observations.append(
                    {
                        "token_id": int(ids[idx]),
                        "text_stripped": decoded[idx],
                        "label": int(rows["y"][idx]),
                        "first_return_after_batches": int(hits[0]) + 1 if hits.size else None,
                        "probability_cb7": float(score[idx]),
                        "probability_cb15": float(score15[idx]),
                        "features": {
                            f: float(v) if np.isfinite(v) else None
                            for f, v in zip(FEATURES, rows["x"][idx], strict=True)
                        },
                    }
                )
            return {"episode": ep.name, "batch": WARMUP, "reference_hits": int(reference[i]), "pair": observations}
    return None


def run(cache: Path, arrays: Path | None) -> Record:
    """Repeat the main study's sample selection and replay with nested feature controls."""
    main_path = HERE / "context_study.json"
    original = json.loads(main_path.read_text())
    tokens, headings = load_reference(cache, arrays)
    prior = estimate_prior(tokens)
    parts, labels = [], []
    for ep, expected in zip(train_episodes(tokens, headings), original["training"]["episodes"], strict=True):
        rows, x = _design(ep, prior)
        mask = rows["batch"] >= WARMUP
        if expected["tokens_sha256"] != ep.meta["tokens_sha256"] or expected["observations"] != int(mask.sum()):
            raise ValueError(f"{ep.name}: original training sample changed")
        parts.append(x[mask])
        labels.append(rows["y"][mask])
    x_train = np.asfortranarray(np.concatenate(parts))
    y = np.concatenate(labels)
    del parts, labels
    if len(y) != original["training"]["observations"] or int(y.sum()) != original["training"]["positives"]:
        raise ValueError("Original training labels or row count changed")
    one = CatBoostClassifier(**PARAMS).fit(x_train[:, -1:], y)
    seven = CatBoostClassifier(**PARAMS).fit(x_train[:, CB7_COLUMNS], y)
    nine = CatBoostClassifier(**PARAMS).fit(x_train[:, CB9_COLUMNS], y)
    fifteen = CatBoostClassifier(**PARAMS).fit(x_train, y)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, random_state=42, max_iter=500))
    logistic.fit(_log_features(x_train[:, CB7_COLUMNS]), y)
    baseline, cb1, cb7, lr7 = (
        "static_prior",
        "catboost_frequency_1",
        "catboost_history_frequency_7",
        "logistic_history_frequency_7",
    )
    cb9, cb15 = "catboost_batch_frequency_9", "history_prior"
    episodes, predictions = [], []
    example = None
    for idx, (ep, expected) in enumerate(zip(transfer_episodes(cache), original["episodes"], strict=True)):
        if expected["tokens_sha256"] != ep.meta["tokens_sha256"]:
            raise ValueError(f"{ep.name}: original transfer window changed")
        rows, x = _design(ep, prior)
        batch, token, labels = rows["batch"], rows["token"], rows["y"]
        measured = batch >= WARMUP
        static = prior[token]
        scores = {
            baseline: static,
            cb1: one.predict_proba(x[:, -1:], thread_count=1)[:, 1],
            cb7: seven.predict_proba(x[:, CB7_COLUMNS], thread_count=1)[:, 1],
            lr7: logistic.predict_proba(_log_features(x[:, CB7_COLUMNS]))[:, 1],
            cb9: nine.predict_proba(x[:, CB9_COLUMNS], thread_count=1)[:, 1],
            cb15: fifteen.predict_proba(x, thread_count=1)[:, 1],
        }
        if idx == 0:
            tokenizer = Tokenizer.from_file(str(cache / "qwen2-tokenizer.json"))
            example = _pair(ep, rows, prior, scores[cb7], scores[cb15], tokenizer)
        metrics = {}
        ref_counts = np.rint(static[measured] * PREFIX_BATCHES).astype(np.int32)
        for name, score in scores.items():
            observed = score[measured]
            ap = score_slices(labels[measured], observed, x[measured, 3])
            matched = matched_concordance(
                batch[measured], labels[measured], observed, ref_counts, x[measured, 2], x[measured, 3]
            )
            cache_replay = replay(batch, token, score, score, warmup=WARMUP, capacity=2048, width=896)
            metrics[name] = {
                "ap": ap,
                "matched": matched,
                "cache": {"2048": {k: v for k, v in cache_replay.items() if k != "blocks"}},
            }
        for name in (baseline, cb15):
            witness = expected["metrics"][name]
            if (
                any(metrics[name][k] != witness[k] for k in ("ap", "matched"))
                or metrics[name]["cache"]["2048"] != witness["cache"]["2048"]
            ):
                raise ValueError(f"{name}: published AP, matches or replay changed")
        predictions.append(
            {"batch": batch[measured], "y": labels[measured], **{k: v[measured] for k, v in scores.items()}}
        )
        episodes.append({"name": ep.name, "tokens_sha256": ep.meta["tokens_sha256"], "metrics": metrics})
        LOG.info("Verified %s", ep.name)
    contrasts = [(baseline, cb1), (cb1, cb7), (baseline, lr7), (lr7, cb7), (cb7, cb9), (cb9, cb15)]
    return {
        "protocol": {
            "purpose": "Post-study ablation on the three previously evaluated windows",
            "main_result_sha256": file_sha(main_path),
            "catboost": PARAMS,
            "predictors_7": [*FEATURES, "reference_batch_presence"],
            "predictors_9": [*FEATURES, *COLUMN_NAMES[:2], "reference_batch_presence"],
            "predictors_15": [*FEATURES, *COLUMN_NAMES, "reference_batch_presence"],
            "logistic": (
                "log1p on six counts/gaps and the recovered reference hit count; "
                "NaN gap=-1 after transform; train-only StandardScaler; C=1, seed=42, max_iter=500"
            ),
            "warmup": WARMUP,
            "capacity": 2048,
            "width": 896,
            "training_rows": len(y),
            "pair_selection": (
                "First measured batch of first window; lexicographically first ID pair with distinct ASCII alphabetic "
                "pieces of >=3 characters, equal reference and local100 counts, local total<=10, opposite labels; "
                "independent of scores."
            ),
        },
        "episodes": episodes,
        "pair_example": example,
        "logistic_iterations": int(logistic[-1].n_iter_[0]),
        "paired_macro_ap": {
            f"{b}_minus_{a}": paired_block_ap([(p["batch"], p["y"], p[a], p[b]) for p in predictions])
            for a, b in contrasts
        },
    }


def main() -> None:
    """Run the ablation using verified local WikiText assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument("--arrays", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "context_controls.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=1):
        result = run(args.cache, args.arrays)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
