import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import core


def by_definition(n, edges):
    """Core numbers and rounds, from a list with every edge in both directions."""
    left = set(range(n))
    cores, rounds = [0] * n, [1] * n
    k = number = 0
    while left:
        degree = {u: sum(edges.count((u, v)) for v in left) for u in left}
        k = max(k, min(degree.values()))
        number += 1
        for u in [u for u in degree if degree[u] <= k]:
            cores[u], rounds[u] = k, number
            left.remove(u)
    return cores, rounds


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
@pytest.mark.parametrize(
    ("few", "many", "copied"),
    [
        (64, 2**14, 2**17),
        (0, 2**14, 2**17),
        (0, 0, 2**17),
        (2**60, 2**14, 2**17),
        (12, 0, -300),  # copies the edges after a few rounds
        (12, 0, -(2**60)),  # never does
    ],
)
def test_each_way_to_remove_a_round(cls, few, many, copied, monkeypatch):
    monkeypatch.setattr(core, "_FEW_EDGES", few)
    monkeypatch.setattr(core, "_MANY_EDGES", many)
    monkeypatch.setattr(core, "_EDGES_COPIED", copied)
    rng = np.random.default_rng(3)
    for n, m in [(1, 1), (12, 10), (20, 30), (20, 90)]:
        rows, cols = np.unique(rng.integers(0, n, (2, m)), axis=1)
        if cls is ga.Graph:
            rows, cols = np.unique(np.sort([rows, cols], axis=0), axis=1)
        G = cls.from_coo(rows, cols, n=n)
        ends = [(u, v) for u, v in zip(rows.tolist(), cols.tolist(), strict=True) if u != v]
        cores, rounds = by_definition(n, ends + [(v, u) for u, v in ends])
        assert ga.core_number(G).to_dense().tolist() == cores
        assert ga.onion_layers(G).to_dense().tolist() == rounds


def test_a_long_path_and_a_clique():
    n = 2001
    G = ga.Graph.from_coo(np.arange(n - 1), np.arange(1, n), n=n)
    assert set(ga.core_number(G).to_dense().tolist()) == {1}
    rounds = np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1))
    np.testing.assert_array_equal(ga.onion_layers(G).to_dense(), rounds)
    G = ga.Graph.from_coo(*np.triu_indices(300, 1), n=300)
    assert set(ga.core_number(G).to_dense().tolist()) == {299}
