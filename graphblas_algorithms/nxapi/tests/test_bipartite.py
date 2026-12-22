import networkx as nx
import pytest
from networkx.algorithms import bipartite

import graphblas_algorithms as ga


def native(G):
    return (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G)


BIPARTITE = {
    "a path out of order": nx.Graph([(2, 0), (0, 3), (3, 1)]),
    "two components and an isolated node": nx.Graph({"a": ["b", "c"], "d": ["e"], "f": []}),
    "a directed even cycle": nx.DiGraph([(0, 1), (2, 1), (2, 3), (0, 3)]),
    "one node": nx.empty_graph(1),
    "null": nx.Graph(),
}
NOT_BIPARTITE = {
    "a triangle beside an edge": nx.Graph([(0, 1), (2, 3), (3, 4), (4, 2)]),
    "a self-loop": nx.Graph([(0, 1), (1, 1)]),
    "a directed triangle": nx.DiGraph([(0, 1), (0, 2), (1, 2)]),
}


@pytest.mark.parametrize("G", BIPARTITE.values(), ids=BIPARTITE)
def test_color(G):
    assert bipartite.is_bipartite(native(G)) is True
    colors = bipartite.color(native(G))
    assert colors.keys() == set(G)
    assert set(colors.values()) <= {0, 1}
    assert all(colors[u] != colors[v] for u, v in G.edges)
    assert all(colors[v] == 0 for v in nx.isolates(G))


@pytest.mark.parametrize("G", NOT_BIPARTITE.values(), ids=NOT_BIPARTITE)
def test_not_bipartite(G):
    assert bipartite.is_bipartite(native(G)) is False
    with pytest.raises(nx.NetworkXError, match="not bipartite"):
        bipartite.color(native(G))


def test_sets():
    for G in [nx.path_graph(5), nx.path_graph(4, create_using=nx.DiGraph), nx.empty_graph(1)]:
        assert set(map(frozenset, bipartite.sets(native(G)))) == set(
            map(frozenset, bipartite.sets(G))
        )
    assert bipartite.sets(native(nx.path_graph(4)), top_nodes=[1, 3]) == ({1, 3}, {0, 2})
    with pytest.raises(nx.AmbiguousSolution, match="Disconnected"):
        bipartite.sets(native(nx.empty_graph(2)))
    with pytest.raises(nx.NetworkXPointlessConcept):
        bipartite.sets(native(nx.Graph()))
    with pytest.raises(nx.NetworkXError, match="not bipartite"):
        bipartite.sets(native(nx.cycle_graph(3)))


@pytest.mark.parametrize(
    "nodes", [{"a", "d"}, {"b", "c", "d", "f"}, {"a", "d", "other"}, {"a"}, {"b", "d"}, set()]
)
def test_is_bipartite_node_set(nodes):
    G = BIPARTITE["two components and an isolated node"]
    assert bipartite.is_bipartite_node_set(native(G), nodes) is (
        bipartite.is_bipartite_node_set(G, nodes)
    )


def test_is_bipartite_node_set_errors():
    with pytest.raises(nx.AmbiguousSolution, match="duplicates"):
        bipartite.is_bipartite_node_set(native(nx.path_graph(3)), [0, 0])
    with pytest.raises(nx.NetworkXError, match="not bipartite"):
        bipartite.is_bipartite_node_set(native(nx.cycle_graph(3)), [0])
    with pytest.raises(nx.NetworkXNotImplemented):
        bipartite.is_bipartite_node_set(native(nx.DiGraph([(0, 1)])), [0])


@pytest.mark.parametrize("make", [nx.Graph, nx.DiGraph])
def test_density(make):
    G = make([(0, 3), (1, 3), (1, 4)])
    for nodes in [[3, 4], [0, 1]]:
        assert bipartite.density(native(G), nodes) == bipartite.density(G, nodes)
    assert bipartite.density(native(make()), []) == 0
