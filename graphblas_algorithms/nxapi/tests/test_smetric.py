import networkx as nx
import pytest


def _graph(edges=(), nodes=(), create_using=nx.Graph):
    G = create_using(edges)
    G.add_nodes_from(nodes)
    return G


def _weighted():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 5.0), (1, 2, 0.5), (0, 0, 3.0)])
    return G


GRAPHS = {
    "digraph": lambda: _graph([(1, 2), (2, 3), (3, 4), (1, 4)], create_using=nx.DiGraph),
    "digraph with a self-loop": lambda: _graph(
        [(1, 2), (2, 3), (3, 4), (1, 4), (2, 2)], create_using=nx.DiGraph
    ),
    "digraph of self-loops only": lambda: _graph([(1, 1), (2, 2)], create_using=nx.DiGraph),
    "random digraph": lambda: nx.gnp_random_graph(40, 0.3, seed=42, directed=True),
    "triangle": lambda: _graph([(1, 2), (2, 3), (1, 3)]),
    "triangle with two self-loops": lambda: _graph([(1, 2), (2, 3), (1, 3), (1, 1), (2, 2)]),
    "path and an isolated node": lambda: _graph([(1, 2), (2, 3)], [9]),
    "a lone self-loop": lambda: _graph([(1, 1)]),
    "weighted, with a self-loop": _weighted,
    "labels that are not a range": lambda: _graph([("x", "y"), ("y", "y")], ["z"]),
    "null graph": nx.Graph,
    "null digraph": nx.DiGraph,
}


@pytest.mark.parametrize("make", GRAPHS.values(), ids=GRAPHS)
def test_s_metric_follows_networkx(make):
    """Each edge counted once, a self-loop at both ends of its node's degree; a float."""
    expected = nx.s_metric(make())
    got = nx.s_metric(make(), backend="graphblas")
    assert got == expected
    assert type(got) is float
