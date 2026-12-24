"""What the wrappers for NetworkX do not show: `nxapi/tests/test_bipartite.py` has the rest."""

import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import bipartite


def _pairs(G, matching):
    return {frozenset(pair) for pair in G.vector_to_dict(matching, values_are_keys=True).items()}


def test_every_component_has_its_own_two_sides():
    G = ga.Graph.from_edges(["a", "b", "d", "f"], ["b", "c", "e", "e"], nodes=[*"abcdef", "alone"])
    matching = bipartite.maximum_matching(G)
    assert matching.nvals == 4
    assert ga.is_matching(G, matching)
    assert G.vector_to_set(bipartite.minimum_vertex_cover(G)) == {"b", "e"}


def test_only_edges_between_the_two_sides_count():
    G = ga.Graph.from_edges(["a", "a", "b", "c"], ["b", "c", "c", "d"], [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ga.exceptions.NotBipartite):
        bipartite.maximum_matching(G)
    with pytest.raises(ga.exceptions.NotBipartite):
        bipartite.minimum_vertex_cover(G)
    side = Vector.from_coo([0, 1, 3], [True, True, False], size=4)  # "a" and "b", and not "d"
    for nodes in [["a", "b"], ["c", "d"], side]:
        assert bipartite.maximum_matching(G, nodes).nvals == 2  # both only know "c"
        assert G.vector_to_set(bipartite.minimum_vertex_cover(G, nodes)) == {"c"}
    assert len(_pairs(G, bipartite.minimum_edge_cover(G, ["c"]))) == 3
    with pytest.raises(ValueError, match=r"'[ab]' has no edge to the other side"):
        bipartite.minimum_edge_cover(G, ["d"])
    # The side with fewer nodes is "a", and then "b", "c" and "d" may be left alone
    assert _pairs(G, bipartite.minimum_weight_full_matching(G, ["a"])) == {frozenset("ab")}
    with pytest.raises(ValueError, match="leaves nodes of both sides alone"):
        bipartite.minimum_weight_full_matching(G, side)


@pytest.mark.parametrize("make", [ga.DiGraph, lambda A: A])
def test_the_lower_weight_counts_if_edges_go_both_ways(make):
    #    2  3
    # 0  5  4  and the other way round 1 for 2 -> 0, 9 for 3 -> 1
    # 1  2  3
    A = Matrix.from_coo([0, 0, 1, 1, 2, 3], [2, 3, 2, 3, 0, 1], [5, 4, 2, 3, 1, 9])
    for nodes in ([0, 1], [2, 3]):
        found = bipartite.minimum_weight_full_matching(make(A), nodes)
        assert found.to_dict() == {0: 2, 2: 0, 1: 3, 3: 1}  # 1 + 3, and not 4 + 2
    assert bipartite.maximum_matching(make(A)).nvals == 4
    assert bipartite.minimum_vertex_cover(make(A)).nvals == 2


@pytest.mark.parametrize("weight", [np.nan, -np.inf])
def test_weights_that_cannot_be_added_up(weight):
    G = ga.Graph.from_edges(["a", "a"], ["b", "c"], [1.0, weight])
    with pytest.raises(ValueError, match="must not be NaN or -inf"):
        bipartite.minimum_weight_full_matching(G, ["a"])
    assert bipartite.maximum_matching(G).nvals == 2
