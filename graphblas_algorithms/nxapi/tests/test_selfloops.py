import networkx as nx
import pytest

import graphblas_algorithms as ga


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize(
    "edges",
    [
        [],
        [("a", "b", 1), ("b", "c", 1)],
        [("a", "a", 1), ("b", "b", 1)],
        # a self-loop of weight 0 is still an edge
        [("a", "a", 0), ("a", "b", 2), ("b", "a", 2), ("c", "c", -1.5), ("c", "b", 1)],
    ],
    ids=["no edges", "no self-loops", "only self-loops", "both"],
)
def test_number_of_selfloops_follows_networkx(cls, edges):
    G = cls()
    G.add_node("isolated")
    G.add_weighted_edges_from(edges)
    expected = nx.number_of_selfloops(G)
    assert nx.number_of_selfloops(G, backend="graphblas") == expected
    backend_cls = ga.DiGraph if G.is_directed() else ga.Graph
    for weight in [None, "weight"]:
        assert nx.number_of_selfloops(backend_cls.from_networkx(G, weight=weight)) == expected
