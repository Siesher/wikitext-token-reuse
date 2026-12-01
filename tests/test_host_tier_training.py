"""Check the SSD-backed store against dense per-row updates on a tiny trace."""

from __future__ import annotations

import hashlib
import os
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


def test_training_store_keeps_bits_across_cold_bypass_and_dirty_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    trainer = import_module("host_tier_training")
    window = trainer.Window(0, 1, {0}, {0, 1}, [[1], [0, 2]], [[1], [0]], [[0], [1, 2]])
    fd = trainer.open_backing(tmp_path / "rows", buffered=True, btrfs=False)
    expected = trainer.workspace(3)
    for i, row in enumerate(expected):
        trainer.initialize(row, i)
    try:
        store = trainer.InputStore(fd, window)
        for i, ids in enumerate(window.requests):
            active = np.array(ids)
            work, reads = store.gather(active)
            assert reads == window.reads[i]
            work += np.float32(i + 1)
            for t in ids:
                expected[t].view(np.float32)[:] += np.float32(i + 1)
            store.commit(active, np.array(window.writes[i]))
        assert store.verify(window) == hashlib.sha256(memoryview(expected)).hexdigest()
    finally:
        os.close(fd)
