"""Weighted clustering on graphs with a self-loop, a NaN weight, or no edges at all."""

import math

import networkx as nx
import pytest

from graphblas_algorithms import Graph, nxapi
from graphblas_algorithms.tests._graphs import plus_nodes, weighted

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
    "a single node and no edges": lambda: nx.empty_graph(1),
    "two nodes and no edges": lambda: nx.empty_graph(2),
    "integer weights with a self-loop": lambda: weighted(
        [(0, 1, 1), (1, 2, 2), (0, 2, 3), (0, 0, 9)]
    ),
    # It comes first, so that no node of the triangle has its label for a row number
    "an isolated node beside a triangle": lambda: nx.compose(
        nx.empty_graph([9]), weighted(TRIANGLE)
    ),
    "directed triangle": lambda: weighted(DIRECTED_TRIANGLE, nx.DiGraph),
    "directed triangle with a self-loop": lambda: weighted(
        [*DIRECTED_TRIANGLE, (0, 0, 9.0)], nx.DiGraph
    ),
    "directed, one self-loop and nothing else": lambda: weighted([(0, 0, 5.0)], nx.DiGraph),
}


@pytest.mark.parametrize("name", ["clustering", "average_clustering"])
@pytest.mark.parametrize("label", list(GRAPHS))
def test_weighted_clustering_matches_networkx(name, label):
    func = getattr(nx, name)
    expected = func(GRAPHS[label](), weight="weight")
    got = func(GRAPHS[label](), weight="weight", backend="graphblas")
    assert got == pytest.approx(expected)


@pytest.mark.parametrize("label", list(GRAPHS))
def test_weighted_clustering_of_one_node_matches_networkx(label):
    for node in GRAPHS[label]():
        got = nx.clustering(GRAPHS[label](), node, weight="weight", backend="graphblas")
        assert got == pytest.approx(nx.clustering(GRAPHS[label](), node, weight="weight")), node


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_a_weight_of_zero_makes_a_zero_for_count_zeros(cls):
    G = weighted([*DIRECTED_TRIANGLE, (2, 3, 1.0), (3, 0, 0.0), (0, 2, 1.0)], cls)
    for nodes in [None, [0, 3]]:
        args = {"nodes": nodes, "weight": "weight", "count_zeros": False}
        expected = nx.average_clustering(G, **args)
        assert nx.average_clustering(G, **args, backend="graphblas") == pytest.approx(expected)


@pytest.mark.parametrize("first", [None, "weight"])
def test_average_clustering_answers_the_weight_asked_for(first):
    """On one backend graph, no call returns an earlier call's answer for another weight."""
    G = weighted([(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0), (2, 3, 1.0), (1, 3, 9.0), (3, 4, 0.5)])
    GB = Graph.from_networkx(G, weight="weight")
    nxapi.average_clustering(GB, weight=first)
    for weight in [None, "weight"]:
        expected = nx.average_clustering(G, weight=weight)
        assert nxapi.average_clustering(GB, weight=weight) == pytest.approx(expected)


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize(("bad", "nodes"), [((0, 1), {0, 1, 2}), ((5, 4), set())])
def test_a_nan_weight_shows_at_the_nodes_whose_triangles_have_it(cls, bad, nodes):
    """NetworkX's maximum is NaN if such an edge comes first, and then so is every triangle."""
    edges = [*TRIANGLE, (2, 3, 1.0), (3, 4, 2.0), (4, 2, 4.0), (5, 4, 2.0)]
    edges = [edge for edge in edges if edge[:2] != bad]
    G = plus_nodes(cls(), 3, 5, 0, 4, 2, 1)
    G.add_weighted_edges_from([*edges, (*bad, math.nan)])
    # A node's edges come in the order of the nodes, so begin with one that the bad edge is not at
    assert not math.isnan(next(iter(G.edges(data="weight")))[2])
    expected = nx.clustering(G, weight="weight", backend="networkx")
    got = nx.clustering(G, weight="weight", backend="graphblas")
    assert got == pytest.approx(expected, nan_ok=True)
    assert {node for node, value in got.items() if math.isnan(value)} == nodes
    for node in G:
        one = nx.clustering(G, node, weight="weight", backend="graphblas")
        assert one == pytest.approx(got[node], nan_ok=True)
    average = nx.average_clustering(G, weight="weight", backend="graphblas")
    assert math.isnan(average) == bool(nodes)
