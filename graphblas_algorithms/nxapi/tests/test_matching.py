import networkx as nx
import pytest

import graphblas_algorithms as ga


def _graph(seed):
    G = nx.gnp_random_graph(20, 0.15, seed=seed)
    G.add_edges_from([(0, 0), (3, 3)])
    return nx.relabel_nodes(G, "abcdefghijklmnopqrst".__getitem__)


def test_maximal_matching():
    for seed in range(20):
        G = _graph(seed)
        H = ga.Graph.from_networkx(G)
        matching = nx.maximal_matching(H)
        assert type(matching) is set
        assert all(type(edge) is tuple for edge in matching)
        assert nx.is_maximal_matching(G, matching, backend="networkx")
        assert nx.maximal_matching(H) == matching
    assert nx.maximal_matching(ga.Graph.from_coo([], [], n=2)) == set()


def test_maximal_matching_is_for_undirected_graphs():
    with pytest.raises(nx.NetworkXNotImplemented):
        nx.maximal_matching(ga.DiGraph.from_coo([0], [1]))
