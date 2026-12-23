import networkx as nx
import pytest

from graphblas_algorithms.tests._graphs import plus_nodes, weighted

GRAPHS = {
    "digraph": lambda: nx.DiGraph([(1, 2), (2, 3), (3, 4), (1, 4)]),
    "digraph with a self-loop": lambda: nx.DiGraph([(1, 2), (2, 3), (3, 4), (1, 4), (2, 2)]),
    "digraph of self-loops only": lambda: nx.DiGraph([(1, 1), (2, 2)]),
    "random digraph": lambda: nx.gnp_random_graph(40, 0.3, seed=42, directed=True),
    "triangle": lambda: nx.Graph([(1, 2), (2, 3), (1, 3)]),
    "triangle with two self-loops": lambda: nx.Graph([(1, 2), (2, 3), (1, 3), (1, 1), (2, 2)]),
    "path and an isolated node": lambda: plus_nodes(nx.Graph([(1, 2), (2, 3)]), 9),
    "a lone self-loop": lambda: nx.Graph([(1, 1)]),
    "weighted, with a self-loop": lambda: weighted([(0, 1, 5.0), (1, 2, 0.5), (0, 0, 3.0)]),
    "labels that are not a range": lambda: plus_nodes(nx.Graph([("x", "y"), ("y", "y")]), "z"),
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
