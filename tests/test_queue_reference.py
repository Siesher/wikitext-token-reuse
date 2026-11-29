"""Check that optimizer-state placement preserves a complete CPU training trajectory."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray


def test_muon_training_survives_eviction_and_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    if not hasattr(torch.optim, "Muon"):
        pytest.skip("The reference decoder requires torch.optim.Muon")
    # The reference trainer is a source-tree tool, outside the installed token_reuse package.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    trainer = import_module("queue_reference.trainer")

    class PinToken:
        def __init__(self, token: int) -> None:
            self.keep = np.array([token], dtype=np.int64)

        def step(self, ids: NDArray[np.int64], counts: NDArray[np.int64]) -> NDArray[np.int64]:
            return self.keep

    tokens = np.array([[0, 1, 0, 1], [1, 2, 2, 1], [0, 3, 0, 3], [1, 2, 1, 2]], dtype=np.int64)
    evaluation = np.array([[0, 3, 1, 2]], dtype=np.int64)
    geometry = trainer.Geometry(vocab=4, width=8, context=4, group=2, heads=2)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            keep_zero, keep_one = [
                trainer.train(
                    PinToken(token), tokens, evaluation, g=geometry, depth=1, k=1, warm=1, device=torch.device("cpu")
                )
                for token in (0, 1)
            ]
    finally:
        torch.set_num_threads(threads)

    assert (keep_zero["hits"], keep_one["hits"]) == (1, 2)
    assert keep_zero["measured_bytes"]["moment_h2d"] > keep_one["measured_bytes"]["moment_h2d"] > 0
    assert keep_zero["muon_fp32_buffers"] == keep_one["muon_fp32_buffers"] == 4
    assert set(keep_zero["state_sha256"]) == {
        "input_weights_and_moments",
        "body_weights",
        "muon_momentum",
        "adam_moments",
    }
    assert keep_zero["state_sha256"] == keep_one["state_sha256"]
    np.testing.assert_array_equal(keep_zero["train_nll"], keep_one["train_nll"])
    np.testing.assert_array_equal(keep_zero["eval_nll"], keep_one["eval_nll"])
