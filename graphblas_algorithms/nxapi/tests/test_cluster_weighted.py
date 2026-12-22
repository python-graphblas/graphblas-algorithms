"""Weighted clustering on graphs with a self-loop, or with no edges at all."""

import networkx as nx
import pytest

from graphblas_algorithms import Graph, nxapi


def weighted(edges, directed=False, nodes=()):
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(nodes)
    G.add_weighted_edges_from(edges)
    return G


TRIANGLE = ((0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0))
DIRECTED_TRIANGLE = ((0, 1, 1.0), (1, 2, 2.0), (2, 0, 3.0))

GRAPHS = {
    "triangle": lambda: weighted(TRIANGLE),
    "triangle, a self-loop lighter than the heaviest edge": lambda: weighted(
        [*TRIANGLE, (0, 0, 0.5)]
    ),
    "triangle, a self-loop heavier than every edge": lambda: weighted([*TRIANGLE, (0, 0, 9.0)]),
    "triangle, two self-loops": lambda: weighted([*TRIANGLE, (0, 0, 9.0), (1, 1, 4.0)]),
    "path with a self-loop": lambda: weighted([(0, 1, 1.0), (1, 2, 2.0), (0, 0, 5.0)]),
    "one self-loop and nothing else": lambda: weighted([(0, 0, 5.0)]),
    "a single node and no edges": lambda: weighted([], nodes=[0]),
    "two nodes and no edges": lambda: weighted([], nodes=[0, 1]),
    "integer weights with a self-loop": lambda: weighted(
        [(0, 1, 1), (1, 2, 2), (0, 2, 3), (0, 0, 9)]
    ),
    "an isolated node beside a triangle": lambda: weighted(TRIANGLE, nodes=[9]),
    "directed triangle": lambda: weighted(DIRECTED_TRIANGLE, directed=True),
    "directed triangle with a self-loop": lambda: weighted(
        [*DIRECTED_TRIANGLE, (0, 0, 9.0)], directed=True
    ),
    "directed, one self-loop and nothing else": lambda: weighted([(0, 0, 5.0)], directed=True),
}


@pytest.mark.parametrize("name", ["clustering", "average_clustering"])
@pytest.mark.parametrize("label", list(GRAPHS))
def test_weighted_clustering_matches_networkx(name, label):
    func = getattr(nx, name)
    expected = func(GRAPHS[label](), weight="weight")
    got = func(GRAPHS[label](), weight="weight", backend="graphblas")
    if isinstance(expected, dict):
        got = dict(got)
        assert got.keys() == expected.keys()
    assert got == pytest.approx(expected)


@pytest.mark.parametrize("label", list(GRAPHS))
def test_weighted_clustering_of_one_node_matches_networkx(label):
    for node in GRAPHS[label]():
        got = nx.clustering(GRAPHS[label](), node, weight="weight", backend="graphblas")
        assert got == pytest.approx(nx.clustering(GRAPHS[label](), node, weight="weight")), node


@pytest.mark.parametrize("directed", [False, True])
def test_a_weight_of_zero_makes_a_zero_for_count_zeros(directed):
    G = weighted([*DIRECTED_TRIANGLE, (2, 3, 1.0), (3, 0, 0.0), (0, 2, 1.0)], directed)
    expected = nx.average_clustering(G, weight="weight", count_zeros=False)
    got = nx.average_clustering(G, weight="weight", count_zeros=False, backend="graphblas")
    assert got == pytest.approx(expected)


@pytest.mark.parametrize("first", [None, "weight"])
def test_average_clustering_answers_the_weight_asked_for(first):
    """On one backend graph, no call returns an earlier call's answer for another weight."""
    G = weighted([(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0), (2, 3, 1.0), (1, 3, 9.0), (3, 4, 0.5)])
    GB = Graph.from_networkx(G, weight="weight")
    nxapi.average_clustering(GB, weight=first)
    for weight in [None, "weight"]:
        expected = nx.average_clustering(G, weight=weight)
        assert nxapi.average_clustering(GB, weight=weight) == pytest.approx(expected)
