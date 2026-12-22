import networkx as nx
import pytest

import graphblas_algorithms as ga

NAMES = ["fast_could_be_isomorphic", "faster_could_be_isomorphic"]


def native(G):
    return (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G)


GRAPHS = {
    "two triangles": nx.Graph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]),
    "a 6-cycle": nx.cycle_graph(6),
    "a star": nx.star_graph(5),
    "an edge and isolated nodes": nx.Graph({0: [1], 2: [], 3: [], 4: [], 5: []}),
    "six self-loops": nx.Graph([(i, i) for i in range(6)]),
    "four self-loops and an edge": nx.Graph([(0, 0), (1, 1), (2, 2), (3, 3), (4, 5)]),
    "null": nx.Graph(),
}


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("a", GRAPHS)
@pytest.mark.parametrize("b", GRAPHS)
def test_undirected_pairs_match_networkx(name, a, b):
    func = getattr(nx, name)
    assert func(native(GRAPHS[a]), native(GRAPHS[b])) is func(GRAPHS[a], GRAPHS[b])


def test_directed_graphs():
    """Degrees can be compared; the triangles of a digraph are refused, as in NetworkX."""
    path = nx.path_graph(4, create_using=nx.DiGraph)
    star = nx.DiGraph([(0, 1), (0, 2), (0, 3)])
    assert nx.faster_could_be_isomorphic(native(path), native(path)) is True
    for name in NAMES:
        assert getattr(nx, name)(native(path), native(star)) is False
    with pytest.raises(nx.NetworkXNotImplemented, match="directed type"):
        nx.fast_could_be_isomorphic(native(path), native(path))
