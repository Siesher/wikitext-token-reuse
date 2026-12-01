import numpy as np
import pytest

from token_reuse.return_history import ReturnHistoryState, return_history_features


def test_last_batch_of_label_counts_and_incomplete_windows_wait() -> None:
    stream = np.full((203, 2), 9, dtype=np.int32)
    stream[[0, 1, 101, 202]] = 7
    result = return_history_features(stream, [0, 1, 101, 202], [7, 7, 7, 7], batch_size=2)
    # At t=101 both visits 0 and 1 matured, with gaps 1 and 100. At t=202 the gap 101 failed.
    np.testing.assert_allclose(result, [[0, 0.5, 0.5], [0, 0.5, 0.5], [2, 0.75, 0.75], [3, 0.6, 0.6]])


def test_brute_force_last_16_arbitrary_order_and_prefix_invariance() -> None:
    rng = np.random.default_rng(42)
    width, horizon = 4, 3
    blocks = rng.integers(0, 12, size=(160, width), dtype=np.int32)
    batches, tokens = np.array([(t, k) for t, block in enumerate(blocks) for k in set(block)]).T
    order = rng.permutation(len(batches))
    batches, tokens = batches[order], tokens[order]
    actual = return_history_features(blocks, batches, tokens, batch_size=width, horizon=horizon)
    expected = []
    for t, token in zip(batches, tokens, strict=True):
        labels = [
            np.any(blocks[s + 1 : s + horizon + 1] == token) for s in range(t - horizon + 1) if token in blocks[s]
        ]
        recent = labels[-16:]
        expected.append([len(labels), (1 + sum(labels)) / (2 + len(labels)), (1 + sum(recent)) / (2 + len(recent))])
    np.testing.assert_allclose(actual, expected)
    assert np.any((actual[:, 0] > 16) & (np.abs(actual[:, 1] - actual[:, 2]) > 0.05))
    for cut in (1, 7, 81, len(blocks)):
        selected = batches < cut
        prefix = blocks[:cut].reshape(-1)
        with_tail = np.append(prefix, 4)
        shorter = return_history_features(
            with_tail, batches[selected], tokens[selected], batch_size=width, horizon=horizon
        )
        np.testing.assert_array_equal(shorter, actual[selected])


def test_empty_query_and_rejected_invalid_observations() -> None:
    assert return_history_features([], [], []).shape == (0, 3)
    with pytest.raises(ValueError, match="must occur"):
        return_history_features([2, 3], [0], [1], batch_size=2)
    with pytest.raises(ValueError, match="outside the complete"):
        return_history_features([2, 3, 4], [1], [4], batch_size=2)
    with pytest.raises(ValueError, match="width"):
        return_history_features([[2, 3]], [0], [2], batch_size=1)
    with pytest.raises(ValueError, match="positive integer"):
        return_history_features([1], [0], [1], batch_size=1, horizon=0)


def test_streaming_state_owns_a_bounded_delay_queue_and_validates_ids() -> None:
    state = ReturnHistoryState(horizon=2)
    base = state.payload_bytes
    first = np.array([3, 5], dtype=np.int32)
    state.update(first)
    first[:] = 0
    assert state.payload_bytes == base + 8
    state.update([])
    assert state.payload_bytes == base + 8
    with pytest.raises(ValueError, match="strictly increasing"):
        state.update([3, 3])
    np.testing.assert_allclose(state.update([3]), [[1, 2 / 3, 2 / 3]])
    assert state.payload_bytes == base + 4
    np.testing.assert_allclose(state.update([5]), [[1, 1 / 3, 1 / 3]])
