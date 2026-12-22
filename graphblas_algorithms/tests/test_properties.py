"""An off-diagonal reduction read from the triangle matrices the cache already holds."""

import networkx as nx
import pytest

from graphblas_algorithms.classes import DiGraph, Graph


def weighted(directed=False):
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0), (0, 0, 9.0)])
    return G


@pytest.mark.parametrize("key", ["max_element-", "min_element-"])
@pytest.mark.parametrize("cls", [Graph, DiGraph], ids=["Graph", "DiGraph"])
def test_a_reduction_over_the_off_diagonal_after_the_triangle_matrices(cls, key):
    G = cls.from_networkx(weighted(cls is DiGraph), weight="weight")
    G.get_properties("L- U-")  # what the clustering family leaves in the cache
    assert "L-" in G._cache
    assert "U-" in G._cache
    off_diagonal = G._A.select("offdiag").new()
    expected = off_diagonal.reduce_scalar("max" if key.startswith("max") else "min").new()
    assert G.get_property(key).value == expected.value


def test_a_negative_edge_is_not_taken_for_a_negative_self_loop():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, -2.0), (1, 1, 3.0), (1, 2, 4.0)])
    G = DiGraph.from_networkx(G, weight="weight")
    assert G.get_property("has_negative_edges+") is True
    assert G.get_property("has_negative_diagonal") is False
