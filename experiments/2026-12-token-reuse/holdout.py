"""Replay the frozen cold-start policies on the official WikiText-103 validation file.

From the repository root, run:
    uv run --locked python experiments/2026-12-token-reuse/holdout.py

Reads the same model and train assets as cold_start.py. All full validation batches contribute
to predictions or their future labels. Only the incomplete final token block is dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from cold_start import MODEL_DIGEST, ROOT, WARMUP, estimate_prior, fit_blend, load_inputs, run_episode

from token_reuse.article_study import BATCH_SIZE, HORIZON
from token_reuse.cache import Record
from token_reuse.data import DATA_REVISION, TOKENIZER_SHA, TOKENIZER_URL, asset, file_sha
from token_reuse.documents import encode_document_rows

NAME = "wikitext-103-raw-v1/validation-00000-of-00001.parquet"
SOURCE = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{DATA_REVISION}/{NAME}"
METADATA = (
    f"https://huggingface.co/api/datasets/Salesforce/wikitext/tree/{DATA_REVISION}/wikitext-103-raw-v1?expand=true"
)
VALIDATION_SHA = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"


def run(cache: Path, arrays: Path | None, model: Path, validation: Path | None) -> Record:
    """Freeze model and reference prior, then evaluate the single complete validation stream."""
    streams, article = load_inputs(cache, arrays, model)
    train, train_headings = streams["primary"]
    prior = estimate_prior(train)
    blend, recipe = fit_blend(train, train_headings, prior, article)
    baseline = json.loads(Path(__file__).with_name("cold_start.json").read_text(encoding="utf-8"))
    original = baseline["trained_article_prior"]
    if not np.allclose(
        [*recipe["coefficients"], recipe["intercept"]],
        [*original["coefficients"], original["intercept"]],
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("Frozen logistic coefficients differ from the original experiment")
    path = validation or asset(cache, "validation.parquet", SOURCE, VALIDATION_SHA)
    if file_sha(path) != VALIDATION_SHA:
        raise ValueError("Unexpected validation parquet sha256")
    tokenizer = asset(cache, "qwen2-tokenizer.json", TOKENIZER_URL, TOKENIZER_SHA)
    table = pq.read_table(path)
    if table.column_names != ["text"]:
        raise ValueError("Unexpected validation schema")
    lines = [text.rstrip("\n") for text in table["text"].to_pylist() if text is not None and text.strip()]
    tokens, headings = encode_document_rows(lines, tokenizer)
    full_batches, tail = divmod(len(tokens), BATCH_SIZE)
    predict_batches = full_batches - HORIZON
    episode = run_episode(tokens, headings, 0, prior, article, blend, prediction_batches=predict_batches)
    if episode["periods"]["main"]["local_batches_half_open"] != [WARMUP, predict_batches]:
        raise RuntimeError("The evaluation period is not aligned with the frozen warm-up and horizon")
    return {
        "source": SOURCE,
        "revision": DATA_REVISION,
        "metadata": METADATA,
        "source_file_sha256": VALIDATION_SHA,
        "source_file_bytes": path.stat().st_size,
        "tokenizer_sha256": TOKENIZER_SHA,
        "rows": len(table),
        "nonblank_rows": len(lines),
        "tokens": len(tokens),
        "tokens_int32_sha256": hashlib.sha256(memoryview(tokens)).hexdigest(),
        "boundaries_sha256": hashlib.sha256(memoryview(headings)).hexdigest(),
        "article_boundaries": len(headings),
        "full_batches": full_batches,
        "discarded_tail_tokens": tail,
        "batch_tokens": BATCH_SIZE,
        "horizon_batches": HORIZON,
        "reference": baseline["reference"],
        "model_semantic_sha256": MODEL_DIGEST,
        "trained_article_prior": recipe,
        "cache": baseline["cache"],
        "episode": episode,
    }


def main() -> None:
    """Verify inputs, run the held-out replay and save the complete receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/wikitext-token-reuse")
    parser.add_argument(
        "--arrays", type=Path, help="Optional hash-verified token and heading arrays for the training shards."
    )
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/article-selection/selected.cbm")
    parser.add_argument(
        "--validation-parquet", type=Path, help="Optional local copy checked against the pinned LFS SHA-256."
    )
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    opts = parser.parse_args()
    result = run(opts.cache, opts.arrays, opts.model, opts.validation_parquet)
    opts.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
