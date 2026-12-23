import networkx as nx
import pytest


def _graph(edges=(), nodes=(), create_using=nx.Graph):
    G = create_using(edges)
    G.add_nodes_from(nodes)
    return G


UNEVEN = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3), (2, 0), (3, 1)]
UNDIRECTED = {
    "one node": lambda: _graph(nodes=[0]),
    "isolated nodes": lambda: _graph(nodes=[0, 1, 2]),
    "an edge and an isolated node": lambda: _graph([(0, 1)], [2]),
    "triangle": lambda: _graph([(0, 1), (1, 2), (2, 0)]),
    "path": lambda: _graph([(0, 1), (1, 2)]),
    "a self-loop beside a triangle": lambda: _graph([(0, 0), (1, 2), (1, 3), (2, 3)]),
    "two self-loops": lambda: _graph([(0, 0), (1, 1)]),
    "a self-loop and an edge": lambda: _graph([(0, 0), (0, 1)]),
    "a self-loop in a triangle": lambda: _graph([(0, 0), (0, 1), (1, 2), (2, 0)]),
}
DIRECTED = {
    "one node, directed": lambda: _graph(nodes=[0], create_using=nx.DiGraph),
    "isolated nodes, directed": lambda: _graph(nodes=[0, 1], create_using=nx.DiGraph),
    "directed cycle": lambda: _graph([(0, 1), (1, 2), (2, 0)], create_using=nx.DiGraph),
    "directed path": lambda: _graph([(0, 1), (1, 2)], create_using=nx.DiGraph),
    "only the out-degrees differ": lambda: _graph(UNEVEN, create_using=nx.DiGraph),
    "only the in-degrees differ": lambda: _graph(UNEVEN, create_using=nx.DiGraph).reverse(),
    "directed cycle and a self-loop": lambda: _graph(
        [(0, 1), (1, 0), (0, 0)], create_using=nx.DiGraph
    ),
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
