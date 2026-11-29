"""Check evaluation for an episode with no contested retention slots."""

import numpy as np

from token_reuse.article_gate import _prepare
from token_reuse.queue_timing_study import evaluate


def test_empty_risk_set_never_calls_predict_and_has_no_ranking_metric() -> None:
    def unexpected(_: np.ndarray) -> np.ndarray:
        raise AssertionError("A scorer should only receive real candidates")

    trace = _prepare(np.zeros(256, dtype=np.int32), np.array([0]), 1, 1, {2}, 256)
    frozen = {
        "binary_alpha": 1,
        "timing_alpha": 1,
        "timing_family": "rmse",
        "training": {"rmse": {"delay_histogram": [1] * 17}},
    }
    result = evaluate(trace, (2, 150), 4, {"binary": unexpected, "rmse": unexpected}, frozen)
    assert result["raw_score_diagnostics"]["binary"]["concordance"] is None
    assert result["clipped_delay_rmse"]["model"] is None
    assert result["offline_return_flag_reference"]["traffic_bytes"] == 0
