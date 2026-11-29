"""Align causal WikiText article boundaries with the benchmark token stream."""

from __future__ import annotations

from bisect import bisect_left
from operator import itemgetter
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from tokenizers import Tokenizer


def _article_heading(row: str) -> bool:
    """Recognize a complete top-level WikiText heading, including padded source rows."""
    line = row.strip()
    if not (line.startswith("=") and line.endswith("=")) or "\n" in line:
        return False
    title = line[1:-1].strip()
    return bool(title) and not (title.startswith("=") or title.endswith("="))


def encode_document_rows(
    rows: list[str], tokenizer_path: Path, *, chunk_breaks: tuple[int, ...] = (80_000,)
) -> tuple[NDArray[np.int32], NDArray[np.int64]]:
    """Encode rows and return the first token positions following completed article headings.

    Args:
        rows: Nonblank source rows in order, with final newlines removed as in data.read_rows.
        tokenizer_path: Path to the benchmark tokenizer JSON.
        chunk_breaks: Increasing row offsets at which to restart the 2048-row chunking.
            Breaks beyond the available rows are ignored.

    Returns:
        Original token IDs and sorted zero-based token offsets. A new article starts at
        the first token whose source span starts after the heading's line separator.
        A token straddling that separator stays with the header. An end-of-stream
        heading has no following token and contributes no offset.

    Raises:
        ValueError: If the rows are empty or the breaks are not positive and strictly increasing.
    """
    if not rows:
        raise ValueError("No input rows to tokenize")
    if chunk_breaks and (chunk_breaks[0] <= 0 or any(a >= b for a, b in zip(chunk_breaks, chunk_breaks[1:]))):
        raise ValueError("Chunk breaks must be positive and strictly increasing")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    blocks: list[NDArray[np.int32]] = []
    boundaries: list[int] = []
    token_count = 0
    # Match data.encode_rows: part and chunk edges can change BPE merges across newlines.
    part_start = 0
    for part_stop in [b for b in chunk_breaks if b < len(rows)] + [len(rows)]:
        for start in range(part_start, part_stop, 2048):
            chunk = rows[start : min(start + 2048, part_stop)]
            encoding = tokenizer.encode("\n".join(chunk) + "\n", add_special_tokens=False)
            ids = np.asarray(encoding.ids, dtype="<i4")
            blocks.append(ids)
            char_end = 0
            heading_ends = []
            for row in chunk:
                char_end += len(row) + 1
                if _article_heading(row):
                    heading_ends.append(char_end)
            if heading_ends:
                spans = encoding.offsets
                boundaries.extend(token_count + bisect_left(spans, end, key=itemgetter(0)) for end in heading_ends)
            token_count += len(ids)
        part_start = part_stop
    return np.concatenate(blocks), np.array([b for b in boundaries if b < token_count], dtype=np.int64)
