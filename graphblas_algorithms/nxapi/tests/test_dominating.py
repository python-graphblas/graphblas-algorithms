import networkx as nx
import pytest

import graphblas_algorithms as ga


@pytest.mark.parametrize("directed", [False, True])
def test_dominating_set(directed):
    cls = ga.DiGraph if directed else ga.Graph
    for seed in range(20):
        G = nx.gnp_random_graph(20, 0.1, seed=seed, directed=directed)
        G = nx.relabel_nodes(G, "abcdefghijklmnopqrst".__getitem__)
        H = cls.from_networkx(G)
        for node in (None, "a", "q"):
            chosen = nx.dominating_set(H, node)
            assert node is None or node in chosen
            assert nx.is_dominating_set(G, set(chosen), backend="networkx")
            assert nx.dominating_set(H, node) == chosen


def test_dominating_set_from_a_node_that_is_not_in_the_graph():
    G = nx.path_graph(3)
    with pytest.raises(nx.NetworkXError, match="node 9 is not in G"):
        nx.dominating_set(ga.Graph.from_networkx(G), 9)


def test_dominating_set_of_a_graph_with_no_nodes():
    assert nx.dominating_set(ga.Graph.from_coo([], [])) == set()
