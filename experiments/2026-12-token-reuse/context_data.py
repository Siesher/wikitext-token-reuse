"""Reproduce the prefix, reset histories, and sealed second-shard episodes for the context study."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from token_reuse.article_study import BATCH_SIZE, HORIZON, _features
from token_reuse.continuation import evaluation_rows
from token_reuse.data import PARQUET_SHA, PARQUET_URL, TOKENIZER_SHA, TOKENIZER_URL, Array, asset, read_rows
from token_reuse.dispersion import build_dispersion
from token_reuse.documents import encode_document_rows
from token_reuse.queue_study import SECOND_SHA, SECOND_URL

ROOT = Path(__file__).resolve().parents[2]
WARMUP = 99
MEASURED = 450
OBSERVED = WARMUP + MEASURED
TOTAL = OBSERVED + HORIZON
TRAIN_STARTS = (6_100, 6_900, 7_700, 8_500, 9_300)
TRANSFER_STARTS = (525_000, 533_500, 542_000)
SOURCE_ROWS = 8_000


@dataclass(frozen=True)
class Episode:
    """Local tokens include lookahead for labels. Model inputs end at the last observed batch."""

    name: str
    tokens: Array
    headings: Array
    meta: dict[str, Any]


def _digest(values: Array) -> str:
    return hashlib.sha256(memoryview(values)).hexdigest()


def load_reference(cache: Path, arrays: Path | None = None) -> tuple[Array, Array]:
    """Load verified tokens and heading positions for the original 100,000 nonempty rows."""
    if arrays is None:
        source = asset(cache, "train.parquet", PARQUET_URL, PARQUET_SHA)
        tokenizer = asset(cache, "qwen2-tokenizer.json", TOKENIZER_URL, TOKENIZER_SHA)
        texts, _ = read_rows([source], 100_000)
        tokens, headings = encode_document_rows(texts, tokenizer)
    else:
        tokens = np.load(arrays / "primary-tokens.npy", mmap_mode="r", allow_pickle=False)
        headings = np.load(arrays / "primary-headings.npy", mmap_mode="r", allow_pickle=False)
    published = json.loads((ROOT / "reports" / "article-model-selection.json").read_text())
    if (
        _digest(tokens) != published["tokens_sha256"]["primary"]
        or _digest(headings) != published["headings_sha256"]["primary"]
    ):
        raise ValueError("Reference tokenization or heading positions differ from the original project")
    return tokens, headings


def _episode(name: str, tokens: Array, headings: Array, start_batch: int, meta: dict[str, Any]) -> Episode:
    start = start_batch * BATCH_SIZE
    stop = start + TOTAL * BATCH_SIZE
    if not 0 <= start < stop <= len(tokens):
        raise ValueError(f"{name} needs {TOTAL} complete batches after offset {start_batch}")
    stream = tokens[start:stop]
    boundaries = headings[(headings >= start) & (headings < stop)] - start
    return Episode(
        name,
        stream,
        boundaries,
        {
            **meta,
            "tokenizer_sha256": TOKENIZER_SHA,
            "local_token_count": len(stream),
            "scored_batches_half_open": [WARMUP, OBSERVED],
            "future_label_batches": HORIZON,
            "tokens_sha256": _digest(stream),
            "headings_sha256": _digest(boundaries),
        },
    )


def train_episodes(tokens: Array, headings: Array) -> Iterator[Episode]:
    """Yield disjoint labeled episodes from the first shard after the 6,000-batch reference."""
    for start in TRAIN_STARTS:
        yield _episode(
            f"train_{start}",
            tokens,
            headings,
            start,
            {"parquet_sha256": PARQUET_SHA, "source_batches_half_open": [start, start + TOTAL]},
        )


def _windows(source: Path) -> Iterator[tuple[int, list[str]]]:
    """Read the three raw-text slices in one scan, using the benchmark's exact nonempty-row rule."""
    parquet = pq.ParquetFile(source)
    if parquet.schema_arrow.names != ["text"]:
        raise ValueError("Expected the original single text column")
    index = 0
    starts = iter(TRANSFER_STARTS)
    start = next(starts)
    rows: list[str] = []
    for batch in parquet.iter_batches(columns=["text"], batch_size=4096):
        for value in batch.column(0).to_pylist():
            if value is None or not value.strip():
                continue
            if index >= start:
                rows.append(value.rstrip("\n"))
            index += 1
            if len(rows) == SOURCE_ROWS:
                yield start, rows
                rows = []
                new_start = next(starts, None)
                if new_start is None:
                    return
                start = new_start
    raise ValueError(f"Second shard ended at {index} nonempty rows inside a requested interval")


def transfer_episodes(cache: Path) -> Iterator[Episode]:
    """Encode independent, previously unused row intervals and yield the first 649 batches from each."""
    source = asset(cache, "train-second.parquet", SECOND_URL, SECOND_SHA)
    tokenizer = asset(cache, "qwen2-tokenizer.json", TOKENIZER_URL, TOKENIZER_SHA)
    for start, rows in _windows(source):
        tokens, headings = encode_document_rows(rows, tokenizer, chunk_breaks=())
        yield _episode(
            f"transfer_{start}",
            tokens,
            headings,
            0,
            {
                "parquet_sha256": SECOND_SHA,
                "source_nonempty_rows_half_open": [start, start + SOURCE_ROWS],
                "source_tokens": len(tokens),
                "source_tokens_used_half_open": [0, TOTAL * BATCH_SIZE],
                "source_tokens_sha256": _digest(tokens),
            },
        )


def make_rows(episode: Episode) -> dict[str, Array]:
    """Build sorted token observations, six inputs and the matched fourteen-feature article baseline."""
    rows = evaluation_rows(episode.tokens, 0, OBSERVED)
    stop = OBSERVED * BATCH_SIZE
    offsets, extra = build_dispersion(episode.tokens[:stop], episode.headings[episode.headings < stop])
    if rows["known_before"].any() or not np.array_equal(np.diff(offsets), np.bincount(rows["batch"])):
        raise ValueError("Episode requires empty local history and aligned feature rows")
    rows["article_x"] = _features(rows["x"], extra)
    return rows
