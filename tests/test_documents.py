"""Verify causal heading offsets and exact preservation of benchmark tokenization."""

from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import Whitespace

from token_reuse.data import encode_rows
from token_reuse.documents import encode_document_rows


def test_unicode_titles_subsections_order_and_incomplete_headings(tmp_path: Path) -> None:
    vocab = ["[UNK]", "=", "préface", "Œuvre", "🌍", "BODY1", "BODY2", "X", "Y", "BODY3", "BODY4", "末"]
    tokenizer = Tokenizer(WordLevel(vocab={v: i for i, v in enumerate(vocab)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    rows = [
        "préface",
        "  = Œuvre 🌍 =  ",
        "BODY1",
        " = = X = = ",
        "BODY2",
        "=== Y ===",
        " = X = Y = ",
        "BODY3",
        " = unfinished",
        "BODY4",
        " = 末 = ",
    ]
    ids, boundaries = encode_document_rows(rows, path)
    expected_ids, _ = encode_rows(rows, tokenizer)
    np.testing.assert_array_equal(ids, expected_ids)
    assert ids.dtype == np.int32 and boundaries.dtype == np.int64
    assert np.array_equal(boundaries, np.flatnonzero(np.isin(ids, [vocab.index("BODY1"), vocab.index("BODY3")])))
    # The first title begins in a 4-token batch, but its closing delimiter lies in the next batch.
    assert boundaries[0] == 5


def test_chunk_and_part_edges_and_tokens_straddling_newlines(tmp_path: Path) -> None:
    # With this BPE, joining rows across a chunk or part edge changes the emitted IDs.
    vocab = ["?", "x", "y", "=", "\n", " ", "é", "\nx"]
    tokenizer = Tokenizer(BPE(vocab={v: i for i, v in enumerate(vocab)}, merges=[("\n", "x")], unk_token="?"))
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    rows = ["x"] * 80_002
    rows[1:3] = ["= é =", "xy"]
    rows[2047] = rows[79_999] = "= é ="
    ids, boundaries = encode_document_rows(rows, path)
    expected_ids, _ = encode_rows(rows, tokenizer)
    np.testing.assert_array_equal(ids, expected_ids)
    # The separator after the first heading merges with x, so only y starts in the new row.
    # A title at either physical split ends before the independent encoding of the next x.
    assert ids[boundaries].tolist() == [vocab.index("y"), vocab.index("x"), vocab.index("x")]
    split_indices = [len(encode_rows(rows[:n], tokenizer)[0]) for n in (2048, 80_000)]
    assert boundaries.tolist() == [int(np.flatnonzero(ids == vocab.index("y"))[0]), *split_indices]


def test_empty_input_has_same_error_as_benchmark(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No input rows"):
        encode_document_rows([], tmp_path / "unused.json")


def test_requested_break_preserves_terminal_heading_at_extension(tmp_path: Path) -> None:
    vocab = ["?", "x", "=", "\n", " ", "\nx"]
    tokenizer = Tokenizer(BPE(vocab={v: i for i, v in enumerate(vocab)}, merges=[("\n", "x")], unk_token="?"))
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    rows = ["x", "x", "= x =", "x", "x"]
    ids, boundaries = encode_document_rows(rows, path, chunk_breaks=(1, 3))
    first, _ = encode_rows(rows[:1], tokenizer)
    middle, _ = encode_rows(rows[1:3], tokenizer)
    extension, _ = encode_rows(rows[3:], tokenizer)
    assert np.array_equal(ids, np.concatenate([first, middle, extension]))
    assert boundaries.tolist() == [len(first) + len(middle)]
    assert ids[boundaries].tolist() == [vocab.index("x")]
    for breaks in ((0,), (-2,), (2, 2), (3, 1)):
        with pytest.raises(ValueError, match="strictly increasing"):
            encode_document_rows(rows, path, chunk_breaks=breaks)
