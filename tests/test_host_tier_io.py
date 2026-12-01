"""Small exact checks for NVMe row-service traces and demand-paged updates."""

import hashlib
import os
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def io(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    return import_module("host_tier_io")


def test_required_extents_and_verified_mmap(tmp_path: Path, io: ModuleType) -> None:
    window = io.Window(8, 2, {0, 1}, {0, 1, 3}, [[1, 3], [2, 3], [0, 2]], [[3], [], [0]], [[0], [1], [2]])
    assert io.fixture_ids(window, False) == {3}
    assert io.fixture_ids(window, True) == {0, 1, 3}
    fd = os.open(tmp_path / "rows", os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        record = io.service(window, fd, buffered=True)
    finally:
        os.close(fd)
    base = np.random.default_rng(42).integers(0, 2**32, io.WORDS, dtype=np.uint32)
    digest = hashlib.sha256()
    for token in range(4):
        row = np.bitwise_xor(base, io.row_seed(token))
        for index, req in enumerate(window.requests):
            if token in req:
                row ^= np.uint32(io.update_mask(window.first + index))
        digest.update(row)
    assert record["verified_requested_state_sha256"] == digest.hexdigest()
    assert record["setup_file_write_bytes"] == 3 * io.ROW_BYTES
    assert record["requests"] == 6
    assert record["planned_write_bytes"] is None
    assert record["cache_capacity_bytes"] is None


def test_window_checkpoint_and_offsets(tmp_path: Path, io: ModuleType) -> None:
    batches = np.arange(60) + 10
    requests = np.arange(60) + 1
    offsets = np.arange(61)
    p = tmp_path / "plan.npz"
    args: dict[str, Any] = dict(
        row_bytes=io.ROW_BYTES,
        capacity=1,
        batch_ids=batches,
        initial_residents=[0],
        initial_ids=[0],
        request_ids=requests,
        request_offsets=offsets,
        read_ids=np.empty(0, dtype=int),
        read_offsets=offsets * 0,
        write_ids=requests - 1,
        write_offsets=offsets,
    )
    np.savez(p, **args)
    result = io.load_window(p, 1)
    assert result.first == 40
    assert result.hot == {30}
    assert result.known == set(range(31))
    assert result.requests[0] == [31]
    assert len(result.reads) == 24
    args["request_offsets"] = offsets[::-1]
    np.savez(p, **args)
    with pytest.raises(ValueError, match="Bad offsets"):
        io.load_window(p, 0)
