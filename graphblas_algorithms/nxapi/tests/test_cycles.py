import math

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms.algorithms import cycles


@pytest.mark.parametrize(
    ("G", "expected"),
    [
        (nx.Graph(), math.inf),
        (nx.empty_graph(3), math.inf),
        (nx.disjoint_union(nx.balanced_tree(2, 3), nx.path_graph(4)), math.inf),
        (nx.Graph([(0, 1), (1, 2), (2, 2)]), 1),
        (nx.complete_graph(5), 3),
        (nx.disjoint_union(nx.cycle_graph(4), nx.cycle_graph(3)), 3),
        (nx.grid_2d_graph(5, 6), 4),
        (nx.petersen_graph(), 5),
        (nx.heawood_graph(), 6),
        (nx.disjoint_union(nx.cycle_graph(9), nx.cycle_graph(8)), 8),
        (nx.cycle_graph(51), 51),
    ],
)
@pytest.mark.parametrize("budget", [1, cycles._BUDGET])
def test_girth(G, expected, budget, monkeypatch):
    monkeypatch.setattr(cycles, "_BUDGET", budget)
    girth = nx.girth(G, backend="graphblas")
    assert girth == expected
    assert type(girth) is type(expected)


@pytest.mark.parametrize("budget", [1, 20, cycles._BUDGET])
def test_girth_of_random_graphs(budget, monkeypatch):
    # With a small budget, nodes are walked from in several blocks, of which some are too large.
    monkeypatch.setattr(cycles, "_BUDGET", budget)
    for seed in range(20):
        G = nx.random_labeled_tree(30, seed=seed)
        G.add_edges_from(np.random.default_rng(seed).choice(30, (seed % 4, 2), replace=False))
        G.add_nodes_from(range(30, 40))
        assert nx.girth(G, backend="graphblas") == nx.girth(G, backend="networkx")


def test_girth_of_a_directed_graph():
    with pytest.raises(nx.NetworkXNotImplemented, match="directed"):
        nx.girth(nx.DiGraph([(0, 1)]), backend="graphblas")
