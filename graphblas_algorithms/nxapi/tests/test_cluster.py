import networkx as nx
import pytest

from graphblas_algorithms import DiGraph, nxapi


def test_directed():
    # XXX" is transitivity supposed to work on directed graphs like this?
    G = nx.complete_graph(5, create_using=nx.DiGraph())
    G.remove_edge(1, 2)
    G.remove_edge(2, 3)
    G.add_node(5)
    G2 = DiGraph.from_networkx(G)
    expected = nx.transitivity(G)
    result = nxapi.transitivity(G2)
    assert expected == result
    # clustering
    expected = nx.clustering(G)
    result = nxapi.clustering(G2)
    assert result == expected
    expected = nx.clustering(G, [0, 1, 2])
    result = nxapi.clustering(G2, [0, 1, 2])
    assert result == expected
    for i in range(6):
        assert nx.clustering(G, i) == nxapi.clustering(G2, i)
    # average_clustering
    expected = nx.average_clustering(G)
    result = nxapi.average_clustering(G2)
    assert result == expected
    expected = nx.average_clustering(G, [0, 1, 2])
    result = nxapi.average_clustering(G2, [0, 1, 2])
    assert result == expected
    expected = nx.average_clustering(G, count_zeros=False)
    result = nxapi.average_clustering(G2, count_zeros=False)
    assert result == expected


def _plus_nodes(G, *nodes):
    G.add_nodes_from(nodes)
    return G


def _counts(result):
    return {node: dict(count) for node, count in result.items()}


@pytest.mark.parametrize(
    "make",
    [
        nx.Graph,
        lambda: nx.empty_graph(1),
        lambda: nx.empty_graph(2),
        lambda: _plus_nodes(nx.path_graph(3), 9),
        lambda: _plus_nodes(nx.complete_graph(3), 9),
    ],
    ids=[
        "null",
        "one node",
        "two nodes",
        "path and an isolated node",
        "triangle and an isolated node",
    ],
)
def test_generalized_degree_lists_every_node(make):
    """A node with no neighbours is listed, with an empty count."""
    got = nx.generalized_degree(make(), backend="graphblas")
    assert _counts(got) == _counts(nx.generalized_degree(make()))


def test_generalized_degree_of_one_node_is_keyed_by_triangle_count():
    def make():
        return nx.Graph([("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")])

    for node in make():
        got = nx.generalized_degree(make(), node, backend="graphblas")
        assert dict(got) == dict(nx.generalized_degree(make(), node))


def test_generalized_degree_lists_every_requested_node():
    G = _plus_nodes(nx.complete_graph(3), 9)
    got = nx.generalized_degree(G, iter([0, 9]), backend="graphblas")
    assert _counts(got) == {0: {1: 2}, 9: {}}
