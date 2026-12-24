"""Empty graphs, missing paths and the other small cases of the library."""

from functools import partial

import numpy as np
import pytest
from graphblas import Matrix, Vector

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
    assert ga.eulerian_path(G) == [2, 1, 0]


def test_negative_edge_counts_only_for_the_sources_that_reach_it():
    G = ga.Graph.from_coo([0], [1], -1, n=3)
    assert ga.distances(G, [2]).nvals == 1
    with pytest.raises(Unbounded):
        ga.distances(G, [0])


@pytest.mark.parametrize(("nodes", "expected"), [([], False), ([2], True), ([9], False)])
def test_is_simple_path_of_fewer_than_two_nodes(nodes, expected):
    assert ga.is_simple_path(PATH, nodes) is expected


def test_a_label_that_cannot_be_a_node_is_on_no_path():
    assert not ga.is_simple_path(PATH, [0, [1]])


def test_google_matrix_needs_a_personalization_that_does_not_sum_to_zero():
    with pytest.raises(ZeroDivisionError):
        ga.google_matrix(PATH, personalization=Vector.from_coo([0], [0.0], size=3))


def test_integer_labels_are_not_read_as_row_numbers():
    rows, cols = [0, 1, 2, 3, 4, 5, 6], [1, 2, 3, 0, 5, 6, 7]  # a square and a path
    A = ga.Graph.from_coo(rows, cols).matrix
    G = ga.Graph(A, id_to_key=range(7, -1, -1))
    for func in [
        ga.square_clustering,
        ga.bipartite.latapy_clustering,
        ga.bipartite.node_redundancy,
    ]:
        assert G.vector_to_dict(func(G, [7, 6])) == {7: 1, 6: 1}
        with pytest.raises(KeyError, match="8 is not a node of the graph"):
            func(G, [8])
    assert ga.single_square_clustering(G, 7) == 1
    assert ga.single_square_clustering(G, 0) == 0


def test_an_eulerian_walk_is_a_list_of_labels():
    G = ga.Graph.from_edges(["d", "c", "b", "a"], ["c", "b", "a", "d"])  # a square
    walk = ga.eulerian_circuit(G, "b")
    assert walk in (["b", "a", "d", "c", "b"], ["b", "c", "d", "a", "b"])
    H = ga.DiGraph.from_edges(["z", "x"], ["x", "y"])
    assert ga.eulerian_path(H) == ga.eulerian_path(H, "z") == ["z", "x", "y"]


def test_walks_from_no_nodes():
    assert [part.size for part in ga.bfs_labeled_edges(PATH, [])] == [0, 0, 0]
    assert [part.size for part in ga.edge_bfs(PATH, [])] == [0, 0, 0]


@pytest.mark.parametrize(
    ("weights", "total"),
    [
        ([2, 2, 2, 2], 2 + 4 + 2),
        ([1, 9, 2, 3], 1 + 5 + 3),
        ([1, 9, -2, 3], 1 + 1 + 3),
        ([2**62, 1, 2**62, 2**61], 6 * 2**61),  # past the largest integer
    ],
)
def test_group_closeness_adds_weights(weights, total):
    G = ga.DiGraph.from_edges("abcd", "bcde", weights, nodes="ecadb")
    assert ga.group_closeness_centrality(G, ["b", "e"]) == 3 / total


@pytest.mark.parametrize("weight", [None, 2])
def test_closeness_of_a_group_that_not_all_reach(weight):
    """3 -> 0 -> 1 -> 2, and the lengths of one edge differ if there are weights."""
    weights = None if weight is None else [weight, weight, 5]
    G = ga.DiGraph.from_coo([3, 0, 1], [0, 1, 2], weights)
    closeness = ga.group_closeness_centrality
    near = 1 / (weight or 1)  # one node reaches 0, of the three outside
    assert closeness(G, [0], wf_improved=False) == near
    assert closeness(G, [0]) == pytest.approx(near / 3)
    assert closeness(G, [0, 1]) == pytest.approx(near / 2)
    for group in ([], [3], [0, 1, 2, 3]):
        assert closeness(G, group) == closeness(G, group, wf_improved=False) == 0.0
    with pytest.raises(KeyError):
        closeness(G, [0, 1, 2, "absent"])


def test_closeness_does_not_count_the_way_between_members():
    G = ga.DiGraph.from_coo([0, 1], [1, 2], [-1, 3])
    assert ga.group_closeness_centrality(G, [2, 1, 0]) == 0
    assert ga.group_closeness_centrality(G, [2, 0]) == 1 / 3
    G = ga.DiGraph.from_coo([0, 1], [1, 2], [5, -2])
    assert ga.group_closeness_centrality(G, [1, 2]) == 1 / 3  # from 0 to 2, and not 0 or -2 more


def test_a_group_is_a_vector_or_labels():
    S = Vector.from_coo([1], True, size=3)
    for name in ["group_degree_centrality", "group_closeness_centrality"]:
        assert getattr(ga, name)(PATH, S) == getattr(ga, name)(PATH, [1]) == 1


SEARCHES = [
    "bfs",
    "bfs_edges",
    "bfs_successors",
    "bfs_tree",
    "descendants",
    "dfs_edges",
    "dfs_labeled_edges",
    "dfs_tree",
    "predecessor",
    "predecessor_and_length",
]


@pytest.mark.parametrize("name", [*SEARCHES, "descendants_at_distance"])
def test_a_search_from_several_nodes_says_which_functions_take_them(name):
    G = ga.Graph.from_edges("ab", "bc", [1, 2])
    args = [1] if name == "descendants_at_distance" else []
    for source in [["a", "b"], np.array(["a", "b"])]:
        with pytest.raises(TypeError, match=r"`source` is one node; got a .*bfs_layers.*distances"):
            list(getattr(ga, name)(G, source, *args))  # some are generators


PATHS = [
    ("source target", ga.has_path),
    ("source target", ga.shortest_path),
    ("source target", partial(ga.shortest_path, weighted=False)),
    ("source target", partial(ga.shortest_path, heuristic=lambda node, target: 0)),
    ("source target", ga.shortest_path_length),
    ("source target", partial(ga.shortest_path_length, weighted=False)),
    ("source target", lambda G, a, c: list(ga.all_shortest_paths(G, a, c))),
    ("source", lambda G, a, c: list(ga.all_simple_paths(G, a, [c]))),
    ("source", lambda G, a, c: ga.single_source_shortest_path(G, a)[c]),
    ("target", lambda G, a, c: ga.single_target_shortest_path(G, c)[a]),
]


@pytest.mark.parametrize(("ends", "call"), PATHS)
def test_a_path_from_or_to_several_nodes_says_which_functions_take_them(ends, call):
    # A tuple can be a label, and is one node
    a, b, c = (0, 0), (0, 1), (1, 1)
    G = ga.Graph.from_edges([a, b], [b, c], [1, 2])
    assert call(G, a, c)
    for end in ends.split():
        several = {"source": ([a, b], c), "target": (a, [b, c])}[end]
        advice = {"source": "lengths_and_paths", "target": "distance_to"}[end]
        with pytest.raises(TypeError, match=f"`{end}` is one node; got a list.*{advice}"):
            call(G, *several)
        missing = {"source": ("d", c), "target": (a, "d")}[end]
        with pytest.raises(KeyError, match="'d' is not a node of the graph"):
            call(G, *missing)


def test_the_advice_for_several_nodes_follows_the_edges_their_way():
    G = ga.DiGraph.from_edges("ab", "bc", [1, 2], nodes="cab")
    with pytest.raises(TypeError, match="lengths_and_paths"):
        ga.shortest_path_length(G, ["a", "b"], "c")
    assert G.vector_to_dict(ga.lengths_and_paths(G, ["a", "b"])[0]) == {"a": 0, "b": 0, "c": 2}
    for several in [partial(ga.shortest_path_length, G, "a"), partial(ga.ancestors, G)]:
        with pytest.raises(TypeError, match=r"`distance_to`.*`distances` with `targets=`"):
            several(["b", "c"])
    assert G.vector_to_dict(ga.distance_to(G, ["b", "c"])) == {"a": 1, "b": 0, "c": 0}
    assert ga.distances(G, ["a"], targets=["b", "c"]).to_dense().tolist() == [[1, 3]]


def test_a_matrix_can_be_a_tree():
    path = Matrix.from_coo([0, 1], [1, 2], 1.0, nrows=3, ncols=3)
    both_ways = Matrix.from_coo([0, 1], [1, 0], 1.0)
    for func in [ga.is_tree, ga.is_forest, ga.is_arborescence, ga.is_branching]:
        assert func(path)
        assert not func(both_ways)


def test_a_symmetric_matrix_is_a_directed_graph():
    # The reference and the docstrings say so
    S = PATH.matrix
    assert ga.wiener_index(S) == 2 * ga.wiener_index(PATH)
    assert ga.s_metric(S) == 8 * ga.s_metric(PATH)
    first = Vector.from_coo([0], True, size=3)
    assert ga.cut_size(S, first) == 2 * ga.cut_size(PATH, first)
    assert ga.degree_centrality(S).isclose((2 * ga.degree_centrality(PATH)).new())
