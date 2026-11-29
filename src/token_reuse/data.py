"""Prepare chronological WikiText token-reuse examples and a content-verifiable manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray
from tokenizers import Tokenizer

LOG = logging.getLogger(__name__)
Array = NDArray[Any]
DATA_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
TOKENIZER_REVISION = "91d2aff3f957f99e4c74c962f2f408dcc88a18d8"
PARQUET_URL = (
    f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{DATA_REVISION}/"
    "wikitext-103-raw-v1/train-00000-of-00002.parquet"
)
TOKENIZER_URL = f"https://huggingface.co/Qwen/Qwen2-0.5B/resolve/{TOKENIZER_REVISION}/tokenizer.json"
PARQUET_SHA = "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"
TOKENIZER_SHA = "f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8"
TOKEN_PARTS = {
    "fit": (8_445_017, "3eba60a237381db3a24b692e37e1a71d5e0e3b223ad25099747e4a5439c7dd88"),
    "policy_test": (2_104_303, "1718aa66de3959768faf4c4a56cd6a3099c229c08343b809d2b87135063a124a"),
}
STREAM_SHA = "81aaf1112be5f72c5adc939dbbfe93e9d1f3a2d1331f297e40d250f48aa4f1f1"
FEATURES = ("count_now", "count_10", "count_100", "count_total", "gap_prev", "gap_mean")
VOCAB = 151936
FIELDS = ("x", "h", "y", "batch", "token")
EXPECTED_FILES = {"known_before.npy"} | {f"{split}_{field}.npy" for split in ("train", "valid") for field in FIELDS}


def file_sha(path: Path) -> str:
    """Return a file digest without loading its payload into RAM."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def asset(cache: Path, name: str, url: str, checksum: str) -> Path:
    """Cache an immutable public asset and verify its digest before publication."""
    path = cache / name
    if path.is_file() and file_sha(path) == checksum:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        candidate = Path(scratch) / name
        with urllib.request.urlopen(url, timeout=120) as response, candidate.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        if file_sha(candidate) != checksum:
            raise ValueError(f"Downloaded asset checksum mismatch: {name}")
        candidate.replace(path)
    return path


def parquet_files(path: Path) -> list[Path]:
    """Select train shards in lexical order, including the official zero-padded names."""
    if path.is_file():
        return [path]
    files = sorted(path.glob("train*.parquet"))
    if not files:
        raise FileNotFoundError(f"Expected a parquet file or a directory containing train*.parquet: {path}")
    if len(files) > 1 and any(p.name == "train.parquet" for p in files):
        raise ValueError("Ambiguous directory containing both train.parquet and train shards")
    return files


def read_rows(files: list[Path], limit: int) -> tuple[list[str], dict[str, int]]:
    """Read the first nonblank strings in source order while preserving meaningful whitespace."""
    if limit < 1:
        raise ValueError("Row limit must be positive")
    rows: list[str] = []
    scanned = blank = null = 0
    for path in files:
        parquet = pq.ParquetFile(path)
        if parquet.schema_arrow.names != ["text"]:
            raise ValueError(f"Expected exactly one text column in {path.name}")
        for batch in parquet.iter_batches(columns=["text"], batch_size=2048):
            for text in batch.column(0).to_pylist():
                scanned += 1
                if text is None:
                    null += 1
                elif not isinstance(text, str):
                    raise ValueError("Expected strings in the text column")
                elif not text.strip():
                    blank += 1
                else:
                    rows.append(text.rstrip("\n"))
                    if len(rows) == limit:
                        return rows, {"scanned_rows": scanned, "null_rows": null, "blank_rows": blank}
    raise ValueError(f"Requested {limit} nonempty rows, found {len(rows)}")


def encode_rows(rows: list[str], tokenizer: Tokenizer) -> tuple[Array, dict[str, str]]:
    """Encode notebook-sized chunks, including its newline and 80,000-row part boundary."""
    blocks: list[Array] = []
    digests = {}
    for name, part in (("fit", rows[:80_000]), ("policy_test", rows[80_000:])):
        if not part:
            continue
        digest = hashlib.sha256()
        for offset in range(0, len(part), 2048):
            text = "\n".join(part[offset : offset + 2048]) + "\n"
            ids = np.asarray(tokenizer.encode(text, add_special_tokens=False).ids, dtype="<i4")
            digest.update(memoryview(ids).cast("B"))
            blocks.append(ids)
        digests[name] = digest.hexdigest()
    if not blocks:
        raise ValueError("No input rows to tokenize")
    return np.concatenate(blocks), digests


def cached_tokens(directory: Path) -> tuple[Array, dict[str, str]]:
    """Use the two original, pinned and verified Qwen2 BPE output arrays for offline replay."""
    parts = []
    for name, (length, checksum) in TOKEN_PARTS.items():
        part = np.load(directory / f"{name}.npy", allow_pickle=False, mmap_mode="r")
        if part.dtype != np.dtype("<i4") or part.shape != (length,):
            raise ValueError(f"Unexpected token part geometry: {name}")
        if hashlib.sha256(memoryview(part).cast("B")).hexdigest() != checksum:
            raise ValueError(f"Unexpected token part digest: {name}")
        parts.append(part)
    return np.concatenate(parts), {k: s for k, (_, s) in TOKEN_PARTS.items()}


def split_bounds(n_batches: int, horizon: int = 100, train_fraction: float = 0.8) -> dict[str, tuple[int, int]]:
    """Return half-open ranges with complete histories and uncensored, separated target windows."""
    if horizon < 1 or not 0 < train_fraction < 1:
        raise ValueError("Expected positive horizon and a train fraction strictly between 0 and 1")
    cut = int(train_fraction * n_batches)
    bounds = {"train": (horizon - 1, cut - horizon), "valid": (cut, n_batches - horizon)}
    if any(start >= stop for start, stop in bounds.values()):
        raise ValueError("Not enough complete batches for both purged splits")
    return bounds


def write_arrays(
    stream: Array,
    folder: Path,
    batch_size: int = 1024,
    horizon: int = 100,
    train_fraction: float = 0.8,
    vocab: int = VOCAB,
) -> dict[str, dict[str, int]]:
    """Write each eligible batch-token pair once, in ascending batch and token order."""
    if (
        stream.ndim != 1
        or stream.dtype.kind not in "iu"
        or not stream.size
        or stream.min() < 0
        or stream.max() >= vocab
    ):
        raise ValueError("Expected a nonempty vector of token IDs inside the declared vocabulary")
    if not 1 <= batch_size <= np.iinfo(np.uint16).max:
        raise ValueError("Per-batch counts must fit uint16")
    n = stream.size // batch_size
    bounds = split_bounds(n, horizon, train_fraction)
    blocks = stream[: n * batch_size].reshape(n, batch_size)
    events = [np.unique(block, return_counts=True) for block in blocks]
    offsets = np.r_[0, np.cumsum([ids.size for ids, _ in events], dtype=np.int64)]
    known = np.zeros(vocab, dtype=bool)
    known[stream[: bounds["valid"][0] * batch_size]] = True
    np.save(folder / "known_before.npy", known, allow_pickle=False)
    storage = {}
    locations: dict[int, tuple[dict[str, np.memmap], slice]] = {}
    for split, (start, stop) in bounds.items():
        length = int(offsets[stop] - offsets[start])
        shapes = {
            "x": ("<f4", (length, 6)),
            "h": ("<u2", (length, horizon)),
            "y": ("u1", (length,)),
            "batch": ("<i4", (length,)),
            "token": ("<i4", (length,)),
        }
        storage[split] = arrays = {
            key: np.lib.format.open_memmap(folder / f"{split}_{key}.npy", mode="w+", dtype=dtype, shape=shape)
            for key, (dtype, shape) in shapes.items()
        }
        for t in range(start, stop):
            locations[t] = arrays, slice(offsets[t] - offsets[start], offsets[t + 1] - offsets[start])

    history = np.zeros((vocab, horizon), dtype=np.uint16)
    total = np.zeros(vocab, dtype=np.int64)
    short = np.zeros_like(total)
    count100 = np.zeros_like(total)
    visits = np.zeros(vocab, dtype=np.int32)
    first = np.full(vocab, -1, dtype=np.int32)
    last = first.copy()
    for t, (ids, counts) in enumerate(events):
        slot = t % horizon
        if t >= horizon:
            history[events[t - horizon][0], slot] = 0
        if t >= 10:
            old_ids, old_counts = events[t - 10]
            short[old_ids] -= old_counts
        if t >= 100:
            old_ids, old_counts = events[t - 100]
            count100[old_ids] -= old_counts
        total[ids] += counts
        short[ids] += counts
        count100[ids] += counts
        history[ids, slot] = counts
        if t in locations:
            arrays, span = locations[t]
            x = arrays["x"][span]
            x[:, 0], x[:, 1], x[:, 2], x[:, 3] = counts, short[ids], count100[ids], total[ids]
            x[:, 4:] = np.nan
            seen = visits[ids] > 0
            prev = ids[seen]
            x[seen, 4] = t - last[prev]
            x[seen, 5] = (t - first[prev]) / visits[prev]
            chronological = history[ids]
            width = horizon - slot - 1
            h = arrays["h"][span]
            h[:, :width], h[:, width:] = chronological[:, slot + 1 :], chronological[:, : slot + 1]
            arrays["batch"][span] = t
            arrays["token"][span] = ids
        first[ids[visits[ids] == 0]] = t
        last[ids] = t
        visits[ids] += 1

    following = np.full(vocab, n + horizon, dtype=np.int64)
    for t in reversed(range(n)):
        ids = events[t][0]
        if t in locations:
            arrays, span = locations[t]
            arrays["y"][span] = following[ids] - t <= horizon
        following[ids] = t
    stats = {}
    for split, arrays in storage.items():
        for table in arrays.values():
            table.flush()
        start, stop = bounds[split]
        labels = arrays["y"]
        stats[split] = {
            "start_batch": start,
            "stop_batch_exclusive": stop,
            "rows": len(labels),
            "positives": int(labels.sum()),
        }
    return stats


def _verified(output: Path, request: dict[str, Any]) -> dict[str, Any]:
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["request"] != request:
        raise ValueError(f"Different preparation settings or source data at {output}; use a fresh directory")
    checksums = manifest["array_sha256"]
    if set(checksums) != EXPECTED_FILES or any(file_sha(output / k) != v for k, v in checksums.items()):
        raise ValueError(f"Invalid set of output files or content hash at {output}; use a fresh directory")
    return dict(manifest)


def prepare(
    output: Path,
    *,
    parquet: Path | None = None,
    tokenizer_json: Path | None = None,
    token_parts: Path | None = None,
    cache: Path | None = None,
    rows: int = 100_000,
    batch_size: int = 1024,
    horizon: int = 100,
    train_fraction: float = 0.8,
) -> dict[str, Any]:
    """Build a complete directory atomically or verify a previous run with the same input assets."""
    if tokenizer_json is not None and token_parts is not None:
        raise ValueError("Choose a tokenizer JSON or verified token parts")
    if not 1 <= rows <= 100_000:
        raise ValueError("Expected 1 through 100000 source rows")
    cache = cache or Path.home() / ".cache" / "wikitext-token-reuse"
    files = parquet_files(parquet if parquet is not None else asset(cache, "train.parquet", PARQUET_URL, PARQUET_SHA))
    source_hashes = [file_sha(p) for p in files]
    if token_parts is not None and (rows != 100_000 or source_hashes[0] != PARQUET_SHA):
        raise ValueError("The pinned token parts cover exactly the first 100000 nonempty rows of the official source")
    if token_parts is None:
        tokenizer_json = tokenizer_json or asset(cache, "qwen2-tokenizer.json", TOKENIZER_URL, TOKENIZER_SHA)
        if file_sha(tokenizer_json) != TOKENIZER_SHA:
            raise ValueError("Expected the pinned Qwen/Qwen2-0.5B tokenizer.json")
    request = {
        "schema_version": 1,
        "source_sha256": source_hashes,
        "tokenizer_sha256": TOKENIZER_SHA,
        "rows": rows,
        "batch_size": batch_size,
        "horizon": horizon,
        "train_fraction": train_fraction,
    }
    if (output / "manifest.json").exists():
        return _verified(output, request)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Refusing to replace a populated output without its manifest: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        texts, raw = read_rows(files, rows)
        if token_parts is not None:
            stream, digests = cached_tokens(token_parts)
        else:
            assert tokenizer_json is not None
            stream, digests = encode_rows(texts, Tokenizer.from_file(str(tokenizer_json)))
        stream_sha = hashlib.sha256(memoryview(stream).cast("B")).hexdigest()
        if rows == 100_000 and source_hashes[0] == PARQUET_SHA and stream_sha != STREAM_SHA:
            raise ValueError("Encoded stream differs from the original coursework")
        splits = write_arrays(stream, stage, batch_size, horizon, train_fraction)
        provenance = {
            "source_sha256": source_hashes,
            "token_part_sha256": digests,
            "full_stream_int32_sha256": stream_sha,
            "source_nonempty_rows": rows,
            "token_count": len(stream),
            "full_batches": len(stream) // batch_size,
            "discarded_tail_tokens": len(stream) % batch_size,
            "batch_size": batch_size,
            "horizon": horizon,
            "features": list(FEATURES),
            "vocab_size": VOCAB,
            "tokenizer_revision": TOKENIZER_REVISION,
            **raw,
        }
        manifest = {
            "request": request,
            "provenance": provenance,
            "splits": splits,
            "array_sha256": {name: file_sha(stage / name) for name in sorted(EXPECTED_FILES)},
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        try:
            stage.replace(output)
        except OSError:
            if (output / "manifest.json").is_file():
                return _verified(output, request)
            raise
    return manifest


def main() -> None:
    """Prepare the coursework corpus from local assets or pinned public downloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--parquet", type=Path)
    encoding = parser.add_mutually_exclusive_group()
    encoding.add_argument("--tokenizer-json", type=Path)
    encoding.add_argument("--token-parts", type=Path)
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s")
    result = prepare(**vars(parser.parse_args()))
    LOG.info("Prepared %s", result["splits"])


if __name__ == "__main__":
    main()
