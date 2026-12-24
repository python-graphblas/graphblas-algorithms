import networkx as nx
import pytest

from graphblas_algorithms.tests._graphs import plus_nodes

UNEVEN = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3), (2, 0), (3, 1)]
UNDIRECTED = {
    "one node": lambda: nx.empty_graph(1),
    "one node with a self-loop": lambda: nx.Graph([(0, 0)]),
    "isolated nodes": lambda: nx.empty_graph(3),
    "an edge and an isolated node": lambda: plus_nodes(nx.Graph([(0, 1)]), 2),
    "triangle": lambda: nx.Graph([(0, 1), (1, 2), (2, 0)]),
    "path": lambda: nx.Graph([(0, 1), (1, 2)]),
    "a self-loop beside a triangle": lambda: nx.Graph([(0, 0), (1, 2), (1, 3), (2, 3)]),
    "two self-loops": lambda: nx.Graph([(0, 0), (1, 1)]),
    "a self-loop and an edge": lambda: nx.Graph([(0, 0), (0, 1)]),
    "a self-loop in a triangle": lambda: nx.Graph([(0, 0), (0, 1), (1, 2), (2, 0)]),
}
DIRECTED = {
    "one node, directed": lambda: nx.empty_graph(1, nx.DiGraph),
    "one node with a self-loop, directed": lambda: nx.DiGraph([(0, 0)]),
    "isolated nodes, directed": lambda: nx.empty_graph(2, nx.DiGraph),
    "directed cycle": lambda: nx.DiGraph([(0, 1), (1, 2), (2, 0)]),
    "directed path": lambda: nx.DiGraph([(0, 1), (1, 2)]),
    "regular without the directions": lambda: nx.DiGraph([(0, 1), (0, 2), (1, 2)]),
    "only the out-degrees differ": lambda: nx.DiGraph(UNEVEN),
    "only the in-degrees differ": lambda: nx.DiGraph(UNEVEN).reverse(),
    "directed cycle and a self-loop": lambda: nx.DiGraph([(0, 1), (1, 0), (0, 0)]),
}


@pytest.mark.parametrize("make", [nx.Graph, nx.DiGraph])
def test_is_regular_refuses_the_null_graph(make):
    with pytest.raises(nx.NetworkXPointlessConcept, match="Graph has no nodes"):
        nx.is_regular(make(), backend="graphblas")


@pytest.mark.parametrize(
    "make", [*UNDIRECTED.values(), *DIRECTED.values()], ids=[*UNDIRECTED, *DIRECTED]
)
def test_is_regular_follows_networkx(make):
    """A node with no edges has degree 0, and a self-loop counts at both of its ends."""
    assert nx.is_regular(make(), backend="graphblas") == nx.is_regular(make())


@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("make", [nx.Graph, *UNDIRECTED.values()], ids=["null", *UNDIRECTED])
def test_is_k_regular_follows_networkx(make, k):
    assert nx.is_k_regular(make(), k, backend="graphblas") == nx.is_k_regular(make(), k)
