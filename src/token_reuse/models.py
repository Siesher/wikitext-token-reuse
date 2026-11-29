"""Train token-recurrence classifiers and score one chronological corpus batch at a time."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns
from typing import Any

import joblib
import numpy as np
from filelock import FileLock
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

Array = NDArray[Any]
Predict = Callable[[Array, Array, Array], Array]
LOG = logging.getLogger(__name__)
RULES = ("frequency", "freq100", "recency")
TREES = ("cat6", "cat106", "cat_shape")
METHODS = (*RULES, "logistic", *TREES, "transformer")
SHAPE_FEATURES = (
    "active_batches",
    "effective_batches",
    "mean_position",
    "active_span",
    "first_quarter_share",
    "last_quarter_share",
)


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@dataclass
class Partition:
    """Aligned arrays from one chronological partition."""

    x: Array
    h: Array
    y: Array
    batch: Array
    token: Array

    @classmethod
    def load(cls, data: Path, split: str) -> Partition:
        """Read copy-on-write maps and reject broken dimensions or chronology."""
        raw = cls(
            *(
                np.load(data / f"{split}_{key}.npy", mmap_mode="c", allow_pickle=False)
                for key in ("x", "h", "y", "batch", "token")
            )
        )
        n = len(raw.x)
        if not n or raw.x.shape != (n, 6) or raw.h.shape != (n, 100):
            raise ValueError(f"{split} requires six raw features and 100 chronological counts per row")
        if any(v.shape != (n,) for v in (raw.y, raw.batch, raw.token)):
            raise ValueError(f"Unaligned {split} observation arrays")
        if raw.batch.dtype.kind not in "iu" or raw.token.dtype.kind not in "iu" or raw.h.dtype.kind not in "iu":
            raise ValueError("Expected integer batch IDs, token IDs and count histories")
        if raw.batch.min() < 0 or raw.token.min() < 0 or (raw.batch[1:] < raw.batch[:-1]).any():
            raise ValueError(f"Invalid {split} observation IDs or chronology")
        if not np.isin(raw.y, [0, 1]).all():
            raise ValueError("Recurrence labels must be binary")
        for start in range(0, n, 65_536):
            x, h = raw.x[start : start + 65_536], raw.h[start : start + 65_536]
            if np.isinf(x).any() or np.isnan(x[:, :4]).any() or (x < 0).any():
                raise ValueError("Only the two nonnegative interval features may have missing values")
            if h.min() < 0 or h.max() > np.iinfo(np.int16).max:
                raise ValueError("Count history exceeds the supported int16 counter range")
        return raw


def tree_input(x: Array, history: Array, mode: str) -> Array:
    """Build fixed tree inputs from the six aggregates and the same causal count window."""
    if mode not in TREES or x.ndim != 2 or x.shape[1] != 6 or history.shape != (len(x), 100):
        raise ValueError("Expected a supported tree mode and aligned six-feature, 100-count arrays")
    if mode == "cat6":
        return np.asfortranarray(x, dtype=np.float32)
    extra = 100 if mode == "cat106" else len(SHAPE_FEATURES)
    out = np.empty((len(x), 6 + extra), dtype=np.float32, order="F")
    out[:, :6] = x
    if mode == "cat106":
        out[:, 6:] = history
        return out
    positions = np.arange(100, dtype=np.float32) / 99
    for start in range(0, len(x), 32_768):
        sl = slice(start, start + 32_768)
        h = history[sl].astype(np.float32)
        active = h > 0
        total = h.sum(axis=1)
        denom = np.maximum(total, 1)
        sums_sq = np.einsum("ij,ij->i", h, h)
        out[sl, 6] = active.sum(axis=1)
        out[sl, 7] = total**2 / np.maximum(sums_sq, 1)
        out[sl, 8] = np.einsum("ij,j->i", h, positions) / denom
        out[sl, 9] = np.where(total > 0, 99 - active[:, ::-1].argmax(axis=1) - active.argmax(axis=1), 0)
        out[sl, 10] = h[:, :25].sum(axis=1) / denom
        out[sl, 11] = h[:, -25:].sum(axis=1) / denom
    return out


def _log_input(x: Array) -> Array:
    """Apply log1p and use a fixed first-appearance sentinel before train-only scaling."""
    return np.nan_to_num(np.log1p(np.asarray(x, dtype=np.float64)), copy=False, nan=-1.0)


def _rule(method: str, x: Array, h: Array, batch: Array) -> Array:
    if method == "frequency":
        return x[:, 3] / (batch.astype(np.float64) + 1)
    if method == "recency":
        # Any previously unseen row ranks strictly below all observed gaps, independent of the test end.
        return -np.nan_to_num(x[:, 4].astype(np.float64), nan=float(np.iinfo(np.int64).max))
    return np.asarray(x[:, 2], dtype=np.float64)


def _measure(predict: Predict, rows: Partition) -> tuple[Array, dict[str, Any]]:
    """Time input transformation and inference per corpus batch, including copies back to host."""
    bounds = np.r_[0, np.flatnonzero(rows.batch[1:] != rows.batch[:-1]) + 1, len(rows.batch)]
    groups = [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    warm = min(16, len(groups))
    for sl in groups[:warm]:
        predict(rows.x[sl], rows.h[sl], rows.batch[sl])
    scores = np.empty(len(rows.batch), dtype=np.float64)
    micros: list[float] = []
    for sl in groups:
        x, h, t = rows.x[sl], rows.h[sl], rows.batch[sl]
        begin = perf_counter_ns()
        scores[sl] = predict(x, h, t)
        micros.append((perf_counter_ns() - begin) / 1_000)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite predictions")
    return scores, {
        "batches": len(groups),
        "observations": len(scores),
        "warmup_batches": warm,
        "mean_us_per_batch": float(np.mean(micros)),
        "median_us_per_batch": float(np.median(micros)),
        "p95_us_per_batch": float(np.percentile(micros, 95)),
        "scope": "One host batch of preassembled raw features through transformation, scoring and host output.",
    }


def _fit(
    name: str, train: Partition, dest: Path, *, seed: int, threads: int, epochs: int, batch_size: int, device: str
) -> tuple[Predict, float, dict[str, Any]]:
    """Fit a single frozen recipe and save its native checkpoint when applicable."""
    if name in RULES:
        return lambda x, h, t: _rule(name, x, h, t), 0.0, {}
    begin = perf_counter()
    if name == "logistic":
        pipeline = make_pipeline(StandardScaler(copy=False), LogisticRegression(C=1.0, max_iter=500, random_state=seed))
        with threadpool_limits(limits=min(threads, 2)):
            pipeline.fit(_log_input(train.x), train.y)
        seconds = perf_counter() - begin
        if int(pipeline[-1].n_iter_[0]) >= 500:
            raise RuntimeError("Logistic regression did not converge")
        joblib.dump(pipeline, dest / "logistic.joblib")
        return lambda x, h, t: pipeline.predict_proba(_log_input(x))[:, 1], seconds, {"C": 1.0, "max_iter": 500}
    if name in TREES:
        from catboost import CatBoostClassifier

        config = {
            "iterations": 128,
            "depth": 6,
            "learning_rate": 0.12,
            "border_count": 64,
            "loss_function": "Logloss",
            "random_seed": seed,
            "thread_count": threads,
            "task_type": "CPU",
            "allow_writing_files": False,
            "used_ram_limit": "5gb",
        }
        estimator = CatBoostClassifier(**config)
        estimator.fit(tree_input(train.x, train.h, name), train.y, verbose=False)
        seconds = perf_counter() - begin
        estimator.save_model(str(dest / f"{name}.cbm"))

        def predict(x: Array, h: Array, t: Array) -> Array:
            return np.asarray(estimator.predict_proba(tree_input(x, h, name), thread_count=1)[:, 1])

        return predict, seconds, {**config, "features": int(estimator.n_features_in_), "catboost": version("catboost")}
    import torch

    from .encoder import fit_encoder, predict_encoder

    with threadpool_limits(limits=threads):
        model, details = fit_encoder(
            train.x, train.h, train.y, device=device, seed=seed, epochs=epochs, batch_size=batch_size
        )
    seconds = perf_counter() - begin
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, dest / "transformer.pt")
    return lambda x, h, t: predict_encoder(model, x, h), seconds, details


def train_models(
    data: Path,
    output: Path,
    methods: Sequence[str] = METHODS,
    *,
    device: str = "cpu",
    seed: int = 42,
    threads: int = 10,
    epochs: int = 6,
    batch_size: int = 2048,
) -> dict[str, dict[str, Any]]:
    """Fit methods on a purged training split and atomically publish each method's predictions and report.

    Args:
        data: Directory containing aligned train and valid NPY arrays.
        output: Directory for score vectors, checkpoints and per-method JSON reports.
        methods: Fixed model names, in the requested run order.
        device: Torch device for the encoder. Tree and linear models run on the CPU.
        seed: Estimator and shuffling seed.
        threads: Maximum numerical CPU threads during fitting. Online CPU inference uses one.
        epochs: Encoder training epochs; the study recipe fixes six.
        batch_size: Encoder optimizer minibatch size, independent of corpus batch length.

    Returns:
        Measurements indexed by method name.
    """
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(METHODS):
        raise ValueError(f"Select distinct methods from {METHODS}")
    if threads < 1 or epochs < 1 or batch_size < 1 or seed < 0:
        raise ValueError("Training needs positive threads, epochs, batch size and a nonnegative seed")
    if "transformer" in methods:
        try:
            import torch
        except ImportError as exc:
            raise ValueError("Install the encoder or cuda extra to run the Transformer") from exc
        if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError(f"Unavailable Transformer device: {device}")
    train, valid = (Partition.load(data, split) for split in ("train", "valid"))
    if int(train.batch[-1]) + 100 >= int(valid.batch[0]):
        raise ValueError("Training target windows overlap the validation period")
    if set(methods) - set(RULES) and len(np.unique(train.y)) != 2:
        raise ValueError("Classifier training needs both target classes")
    alignment = {f: _digest(data / f) for f in ("valid_token.npy", "valid_batch.npy")}
    source = _digest(data / "manifest.json") if (data / "manifest.json").exists() else None
    records: dict[str, dict[str, Any]] = {}
    output.mkdir(parents=True, exist_ok=True)
    for name in methods:
        with FileLock(str(output / f".{name}.lock")), TemporaryDirectory(dir=output) as directory:
            tmp = Path(directory)
            predict, seconds, params = _fit(
                name, train, tmp, seed=seed, threads=threads, epochs=epochs, batch_size=batch_size, device=device
            )
            with threadpool_limits(limits=1):
                scores, timing = _measure(predict, valid)
            del predict
            score_file = tmp / f"{name}_scores.npy"
            np.save(score_file, scores, allow_pickle=False)
            row = {
                "method": name,
                "ap": float(average_precision_score(valid.y, scores)) if valid.y.any() else None,
                "train_rows": len(train.y),
                "validation_rows": len(valid.y),
                "seed": seed,
                "fit_seconds": seconds,
                "parameters": params,
                "prediction_timing": timing,
                "score_sha256": _digest(score_file),
                "alignment_sha256": alignment,
                "data_manifest_sha256": source,
                "score_type": "ranking" if name in RULES else "probability",
                "numpy": version("numpy"),
                "scikit_learn": version("scikit-learn"),
            }
            report = tmp / f"{name}.json"
            report.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            for asset in tmp.iterdir():
                if asset != report:
                    asset.replace(output / asset.name)
            report.replace(output / report.name)
            records[name] = row
            LOG.info(
                "%s AP=%s, fit %.2fs, inference %.1f us/batch", name, row["ap"], seconds, timing["mean_us_per_batch"]
            )
    return records


def main() -> None:
    """Run the common model comparison from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train_models(**vars(args))


if __name__ == "__main__":
    main()
