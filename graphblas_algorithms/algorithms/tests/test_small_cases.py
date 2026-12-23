"""Empty graphs, missing paths and the other small cases of the library."""

import networkx as nx
import numpy as np
import pytest
from graphblas import Vector

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.exceptions import PointlessConcept, Unbounded

PATH = ga.Graph.from_coo([0, 1], [1, 2])


@pytest.mark.parametrize(
    "name", ["is_connected", "eccentricity", "diameter", "number_of_spanning_trees"]
)
def test_a_graph_with_no_nodes_has_no_answer(name):
    with pytest.raises(PointlessConcept):
        getattr(ga, name)(ga.Graph.from_coo([], []))


def test_efficiency_is_zero_without_a_path():
    assert ga.efficiency(ga.DiGraph.from_coo([0], [1]), 1, 0) == 0


def test_eulerian_path_of_a_directed_graph_starts_where_more_edges_leave():
    # The start has the greater number
    G = ga.DiGraph.from_coo([2, 1], [1, 0])
    assert ga.eulerian_path(G).to_dense().tolist() == [2, 1, 0]


def test_negative_edge_counts_only_for_the_sources_that_reach_it():
    G = ga.Graph.from_coo([0], [1], -1, n=3)
    assert ga.shortest_path_lengths(G, nodes=[2]).nvals == 1
    with pytest.raises(Unbounded):
        ga.shortest_path_lengths(G, nodes=[0])


@pytest.mark.parametrize(("nodes", "expected"), [([], False), ([2], True), ([9], False)])
def test_is_simple_path_of_fewer_than_two_nodes(nodes, expected):
    assert ga.is_simple_path(PATH, nodes) is expected


def test_google_matrix_needs_a_personalization_that_does_not_sum_to_zero():
    with pytest.raises(ZeroDivisionError):
        ga.google_matrix(PATH, personalization=Vector.from_coo([0], [0.0], size=3))


@pytest.mark.parametrize(
    ("kind", "filled"), [("S", {0, 3}), ("~S", {1, 2}), ("V", {0}), ("~V", {1, 2, 3})]
)
def test_vector_to_nodemap_fills_the_nodes_of_any_mask(kind, filled):
    G = ga.Graph.from_coo([0, 1, 2], [1, 2, 3])
    m = Vector.from_coo([0, 3], [True, False], size=4)
    mask = {"S": m.S, "~S": ~m.S, "V": m.V, "~V": ~m.V}[kind]
    v = Vector.from_coo([2, 3], [7, 8], size=4)
    expected = dict.fromkeys(filled, 0) | {2: 7, 3: 8}
    assert G.vector_to_nodemap(v, mask=mask, fill_value=0) == expected
    assert v.nvals == 2


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("adamic_adar_index", (["a"], ["b"])),
        ("jaccard_coefficient", ("a", ["b"])),
        ("preferential_attachment", ("a", "b")),
        ("square_clustering", (["a", "b"],)),
    ],
)
def test_labels_where_row_numbers_are_wanted(name, args):
    G = ga.Graph.from_networkx(nx.path_graph(["a", "b", "c"]))
    with pytest.raises(TypeError, match=r"Expected row numbers.*got 'a'"):
        getattr(ga, name)(G, *args)


def test_walks_from_no_nodes():
    assert [part.size for part in ga.bfs_labeled_edges(PATH, [])] == [0, 0, 0]
    assert [part.size for part in ga.edge_bfs(PATH, [])] == [0, 0, 0]


def test_a_group_is_a_vector_or_labels():
    S = Vector.from_coo([1], True, size=3)
    for name in ["group_degree_centrality", "group_closeness_centrality"]:
        assert getattr(ga, name)(PATH, S) == getattr(ga, name)(PATH, [1]) == 1


SCORES = ["adamic_adar_index", "jaccard_coefficient", "preferential_attachment"]


@pytest.mark.parametrize("name", SCORES)
def test_scores_of_pairs_take_lists_and_numbers(name):
    score = getattr(ga, name)
    expected = score(PATH, np.array([0, 0]), np.array([1, 2])).tolist()
    assert score(PATH, [0, 0], [1, 2]).tolist() == expected
    assert score(PATH, 0, [1, 2]).tolist() == expected
    assert score(PATH, 0, 2).tolist() == expected[1:]


@pytest.mark.parametrize("name", SCORES)
@pytest.mark.parametrize(("u", "v", "row"), [([0], [3], 3), (9, [0], 9), ([0, -1], [1, 2], -1)])
def test_scores_of_pairs_refuse_rows_that_are_not_there(name, u, v, row):
    with pytest.raises(IndexError, match=f"^{row} is not the row number of one of the 3 nodes"):
        getattr(ga, name)(PATH, u, v)
