import random

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga


def test_a_maximal_independent_set_with_the_nodes_asked_for():
    for seed in range(20):
        G = nx.gnp_random_graph(20, 0.15, seed=seed)
        G = nx.relabel_nodes(G, "abcdefghijklmnopqrst".__getitem__)
        H = ga.Graph.from_networkx(G)
        for nodes in (None, [], ["c"], {"q"}, iter("k")):
            chosen = nx.maximal_independent_set(H, nodes, seed=seed)
            assert G.subgraph(chosen).size() == 0
            assert all(v in chosen or not chosen.isdisjoint(G[v]) for v in G)
        assert "c" in nx.maximal_independent_set(H, ["c"], seed=seed)


def test_the_node_0_in_an_array():
    """`if nodes` is false for it."""
    G = ga.Graph.from_networkx(nx.path_graph(2))
    for seed in range(5):
        assert nx.maximal_independent_set(G, np.array([0]), seed=seed) == {0}


def test_errors():
    G = nx.path_graph(4)
    for graph in (G, ga.Graph.from_networkx(G)):
        with pytest.raises(nx.NetworkXUnfeasible, match="1, 2} is not an independent set"):
            nx.maximal_independent_set(graph, [1, 2], backend="graphblas")
        with pytest.raises(nx.NetworkXUnfeasible, match="9} is not a subset of the nodes"):
            nx.maximal_independent_set(graph, [9], backend="graphblas")
    with pytest.raises(nx.NetworkXUnfeasible, match="0} is not an independent set"):
        nx.maximal_independent_set(ga.Graph.from_networkx(nx.Graph([(0, 0)])), [0])
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.maximal_independent_set(ga.DiGraph.from_networkx(nx.DiGraph(G)))


def test_the_seed():
    H = ga.Graph.from_networkx(nx.gnp_random_graph(60, 0.1, seed=1))
    answer = nx.maximal_independent_set(H, seed=3)
    assert nx.maximal_independent_set(H, seed=3) == answer
    assert nx.maximal_independent_set(H, seed=random.Random(3)) == answer
    random.seed(3)
    assert nx.maximal_independent_set(H) == answer
    assert any(nx.maximal_independent_set(H, seed=seed) != answer for seed in range(5))


def test_no_nodes():
    assert nx.maximal_independent_set(ga.Graph.from_networkx(nx.Graph())) == set()
