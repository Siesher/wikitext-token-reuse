"""Compare the batched offline oracle to exhaustive policy search on small streams."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pytest

from token_reuse.article_gate import ROW_BYTES
from token_reuse.batch_oracle import OfflineWindow


def exhaustive_traffic(batches: list[set[int]], prefix: set[int], warm: set[int], capacity: int, full: bool) -> int:
    """Enumerate all reachable states, charging reads and dirty writes only in measured batches."""
    initial_size = min(capacity, len(warm))
    sizes = [initial_size] if full else range(initial_size + 1)
    costs = {frozenset(s): 0 for size in sizes for s in combinations(warm, size)}
    known = prefix | warm
    for ids in batches:
        following: dict[frozenset[int], int] = {}
        for resident, previous_cost in costs.items():
            pool = resident | ids
            reads = len((ids - resident) & known)
            retained_size = min(capacity, len(pool))
            sizes = [retained_size] if full else range(retained_size + 1)
            for size in sizes:
                cost = previous_cost + reads + len(pool) - size
                for selected in combinations(pool, size):
                    state = frozenset(selected)
                    following[state] = min(following.get(state, cost), cost)
        costs = following
        known = known | ids
    return min(costs.values()) * ROW_BYTES


def test_oracle_matches_all_paths_with_simultaneous_requests_and_warm_initialization() -> None:
    rows = [(0, 0), (1, 2), (0, 1), (2, 3)]
    prefix = (4, 4)
    for warm, *measured in product(rows, repeat=4):
        stream = np.asarray([prefix, warm, *measured]).reshape(-1)
        window = OfflineWindow.prepare(stream, 2, 1, 1, 5)
        for capacity in range(4):
            result = window.simulate(capacity)
            inputs = [set(row) for row in measured], set(prefix), set(warm), capacity
            assert result["traffic_bytes"] == exhaustive_traffic(*inputs, full=True)
            flexible = exhaustive_traffic(*inputs, full=False)
            assert result["optional_initial_fill_lower_bound_bytes"] <= flexible <= result["traffic_bytes"]


def test_no_terminal_flush_cold_initialization_and_stale_warm_rows() -> None:
    window = OfflineWindow.prepare(np.array([1, 2, 1, 3]), 1, 1, 1, 4)
    result = window.simulate(2)
    assert (result["initial_rows"], result["terminal_rows"]) == (1, 2)
    assert (result["cold_misses"], result["misses"]) == (1, 2)
    assert (result["h2d_rows"], result["d2h_rows"]) == (1, 1)


def test_zero_warmup_and_invalid_inputs() -> None:
    window = OfflineWindow.prepare(np.array([1, 2, 1]), 1, 0, 0, 3)
    assert window.simulate(2)["traffic_bytes"] == 0
    with pytest.raises(ValueError, match="capacity"):
        window.simulate(-1)
    with pytest.raises(ValueError, match="window"):
        OfflineWindow.prepare(np.array([1, 2]), 1, 1, 1, 2)
