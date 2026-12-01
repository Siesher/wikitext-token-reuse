"""Paired CatBoost ablation of fixed subword spelling features for rare token reuse."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, brier_score_loss
from tokenizers import Tokenizer

from token_reuse.data import FEATURES, TOKENIZER_SHA, Array, file_sha


def spelling_features(piece: str) -> tuple[int, ...]:
    """Describe a single decoded subword, including incomplete UTF-8 fragments."""
    core = piece.strip()
    return (
        len(core),
        int(piece[:1].isspace()),
        int(core.isalpha()),
        int(any(char.isdigit() for char in core)),
        int(core.istitle()),
        int(core.isupper()),
        int(any(unicodedata.category(char).startswith("P") for char in core)),
        int(any(ord(char) > 127 for char in core)),
        int("\ufffd" in core),
    )


def _rare_rows(rows: Mapping[str, Array]) -> tuple[Array, Array, Array, Array]:
    x = rows["x"]
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or any(rows[k].shape != (len(x),) for k in ("batch", "token", "y")):
        raise ValueError("Expected six history columns and one aligned batch, token and label per row")
    selected = np.flatnonzero((x[:, 3] >= 1) & (x[:, 3] <= 10))
    if not selected.size:
        raise ValueError("At least one rare observation is required")
    order = selected[np.lexsort((rows["token"][selected], rows["batch"][selected]))]
    return np.asarray(x[order], dtype=np.float32), rows["token"][order], rows["y"][order], order


def _cohort_metrics(labels: Array, history: Array, spelling: Array) -> dict[str, int | float | None]:
    n = len(labels)
    positives = int(labels.sum())
    history_ap = float(average_precision_score(labels, history)) if positives else None
    spelling_ap = float(average_precision_score(labels, spelling)) if positives else None
    history_brier = float(brier_score_loss(labels, history)) if n else None
    spelling_brier = float(brier_score_loss(labels, spelling)) if n else None
    return {
        "rows": n,
        "positives": positives,
        "prevalence": positives / n if n else None,
        "history_ap": history_ap,
        "spelling_ap": spelling_ap,
        "delta_ap": spelling_ap - history_ap if history_ap is not None and spelling_ap is not None else None,
        "history_brier": history_brier,
        "spelling_brier": spelling_brier,
        "delta_brier": spelling_brier - history_brier
        if history_brier is not None and spelling_brier is not None
        else None,
    }


def _fixed_switch(labels: Array, general: Array, order: Array, history: Array, spelling: Array) -> dict[str, object]:
    """Score paired substitutions aligned to the original row order, without rescaling probabilities."""
    if general.shape != labels.shape or not np.isfinite(general).all():
        raise ValueError("General-model probabilities must align with all evaluation labels")
    report: dict[str, object] = {
        "protocol": (
            "Descriptive comparison added after the two windows had been examined. For cumulative counts 1 to 10, "
            "replace the general CatBoost6 probabilities by the indicated specialist; leave all other scores intact. "
            "No blending, threshold search or recalibration."
        ),
        "rare_rows": len(order),
        "all_rows": len(labels),
    }
    for name, probabilities in (
        ("general_cat6", general[order]),
        ("history_switch", history),
        ("spelling_switch", spelling),
    ):
        combined = general.copy()
        combined[order] = probabilities
        report[name] = {
            "rare_ap": float(average_precision_score(labels[order], probabilities)) if labels[order].any() else None,
            "rare_brier": float(brier_score_loss(labels[order], probabilities)),
            "all_ap": float(average_precision_score(labels, combined)) if labels.any() else None,
            "all_brier": float(brier_score_loss(labels, combined)),
        }
    return report


def evaluate_rare_spelling(
    data_dir: Path, tokenizer_path: Path, rows: Mapping[str, Array], general_probabilities: Array
) -> dict[str, object]:
    """Train the frozen notebook ablation on the first shard and score supplied causal rows.

    Args:
        data_dir: Directory containing the original split's train_x, train_token, train_batch and train_y NPY files.
        tokenizer_path: Pinned Qwen2 tokenizer JSON used to create the training corpus.
        rows: Evaluation observations with raw history in FEATURES order and aligned token, batch and y arrays.
        general_probabilities: Frozen general CatBoost6 probabilities in the original evaluation-row order.

    Returns:
        JSON-safe sample counts, positive fractions, paired AP and Brier scores for the two prespecified cohorts.
        Undefined metrics for an absent cohort or AP without a positive example are represented by None.
    """
    if file_sha(tokenizer_path) != TOKENIZER_SHA:
        raise ValueError("The spelling ablation requires the original Qwen2 tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    training = {
        key: np.load(data_dir / f"train_{key}.npy", mmap_mode="r", allow_pickle=False)
        for key in ("x", "token", "batch", "y")
    }
    train_x, train_ids, train_y, _ = _rare_rows(training)
    valid_x, valid_ids, valid_y, order = _rare_rows(rows)
    ids = np.union1d(train_ids, valid_ids)
    spelling = np.array(
        [spelling_features(tokenizer.decode([int(i)], skip_special_tokens=False)) for i in ids], dtype=np.float32
    )

    predictions: list[Array] = []
    for include_spelling in (False, True):
        train_features, valid_features = train_x, valid_x
        if include_spelling:
            train_features = np.column_stack((train_x, spelling[np.searchsorted(ids, train_ids)]))
            valid_features = np.column_stack((valid_x, spelling[np.searchsorted(ids, valid_ids)]))
        model = CatBoostClassifier(
            iterations=128,
            depth=6,
            learning_rate=0.1,
            border_count=64,
            loss_function="Logloss",
            random_seed=42,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(train_features, train_y)
        predictions.append(model.predict_proba(valid_features)[:, 1])

    history, extended = predictions
    first = valid_x[:, 3] == 1
    return {
        "train_rows": len(train_y),
        "fixed_switch": _fixed_switch(rows["y"], general_probabilities, order, history, extended),
        "cohorts": {
            "rare_1_10": _cohort_metrics(valid_y, history, extended),
            "first_single": _cohort_metrics(valid_y[first], history[first], extended[first]),
        },
    }
