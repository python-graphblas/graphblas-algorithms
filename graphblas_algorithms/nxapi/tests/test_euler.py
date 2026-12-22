from collections import Counter
from itertools import pairwise

import networkx as nx
import pytest

import graphblas_algorithms as ga

GRAPHS = {
    "a bowtie with a self-loop": nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2), (3, 3)]),
    "a square with a diagonal": nx.Graph([(3, 0), (0, 1), (1, 2), (2, 3), (3, 1)]),
    "a star": nx.star_graph(3),
    "two triangles": nx.Graph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]),
    "an edge and an isolated node": nx.Graph({0: [1], 2: []}),
    "a directed bowtie": nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)]),
    "a directed path and cycle": nx.DiGraph([(2, 1), (1, 0), (0, 2), (2, 3)]),
    "a directed path": nx.DiGraph([(0, 1), (2, 1)]),
    "out-degree 2 more than in-degree": nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3)]),
    "two directed cycles": nx.DiGraph([(0, 1), (1, 0), (2, 3), (3, 2)]),
    "one node": nx.empty_graph(1),
}


def native(G):
    return (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G)


def check_walk(G, edges, source):
    """Whether `edges` is a walk from `source` that takes each edge of `G` once."""
    normal = tuple if G.is_directed() else frozenset
    assert Counter(map(normal, edges)) == Counter(map(normal, G.edges))
    assert all(a[1] == b[0] for a, b in pairwise(edges))
    assert source is None or not edges or edges[0][0] == source


@pytest.mark.parametrize("G", GRAPHS.values(), ids=GRAPHS)
def test_eulerian(G):
    H = native(G)
    assert nx.is_eulerian(H) is nx.is_eulerian(G)
    assert nx.is_semieulerian(H) is nx.is_semieulerian(G)
    for source in [None, *G]:
        has_path = nx.has_eulerian_path(G, source)
        assert nx.has_eulerian_path(H, source) is has_path
        if has_path:
            check_walk(G, list(nx.eulerian_path(H, source)), source)
        else:
            with pytest.raises(nx.NetworkXError, match="no Eulerian paths"):
                next(nx.eulerian_path(H, source))
        if nx.is_eulerian(G):
            circuit = list(nx.eulerian_circuit(H, source))
            check_walk(G, circuit, source)
            assert not circuit or circuit[0][0] == circuit[-1][1]
        else:
            with pytest.raises(nx.NetworkXError, match="not Eulerian"):
                next(nx.eulerian_circuit(H, source))


def test_the_null_graph_and_a_source_that_is_not_a_node():
    for func in [nx.is_eulerian, nx.is_semieulerian, nx.has_eulerian_path]:
        with pytest.raises(nx.NetworkXPointlessConcept):
            func(native(nx.Graph()))
    G = native(nx.path_graph(3))
    with pytest.raises(KeyError):
        nx.has_eulerian_path(G, 99)
    with pytest.raises(nx.NetworkXError, match="99 is not in the graph"):
        next(nx.eulerian_path(G, 99))
    with pytest.raises(nx.NetworkXError, match="99 is not in the graph"):
        next(nx.eulerian_circuit(native(nx.cycle_graph(3)), 99))
