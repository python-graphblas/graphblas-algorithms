import networkx as nx
import pytest

import graphblas_algorithms as ga


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_voterank(cls):
    G = nx.karate_club_graph()
    if cls is ga.DiGraph:
        G = nx.DiGraph(G.edges)
    G.add_edges_from([(0, 0), (5, 5)])
    G = nx.relabel_nodes(G, str)
    H = cls.from_networkx(G)
    for k in (None, 0, 1, 3, 99):
        chosen = nx.voterank(H, k)
        assert type(chosen) is list
        assert chosen == nx.voterank(G, k, backend="networkx")
    assert nx.voterank(H, 99.5) == nx.voterank(H)
    with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
        nx.voterank(H, 2.5)
    assert nx.voterank(cls.from_coo([], [])) == []
