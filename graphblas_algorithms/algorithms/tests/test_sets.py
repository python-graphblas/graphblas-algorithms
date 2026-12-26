import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga

ONE_SET = {
    "boundary_expansion": ga.algorithms.boundary_expansion,
    "is_bipartite_node_set": ga.algorithms.bipartite.is_bipartite_node_set,
    "is_dominating_set": ga.algorithms.is_dominating_set,
    "node_boundary": ga.algorithms.node_boundary,
    "node_expansion": ga.algorithms.node_expansion,
    "volume": ga.algorithms.volume,
}
TWO_SETS = {
    "conductance": ga.algorithms.conductance,
    "cut_size": ga.algorithms.cut_size,
    "edge_boundary": ga.algorithms.edge_boundary,
    "edge_expansion": ga.algorithms.edge_expansion,
    "mixing_expansion": ga.algorithms.mixing_expansion,
    "normalized_cut_size": ga.algorithms.normalized_cut_size,
}


def answer(func, *args):
    rv = func(ga.Graph.from_networkx(nx.path_graph(5)), *args)
    return rv if isinstance(rv, bool | int | float) else rv.to_coo(values=False)[0].tolist()


@pytest.mark.parametrize("name", ONE_SET | TWO_SETS)
def test_false_is_not_in_a_set_and_any_other_value_is(name):
    """The nodes 0, 2 and 4 of a path, one side of it, or 0 and 2 against 3 and 4."""
    func = (ONE_SET | TWO_SETS)[name]
    if name in ONE_SET:
        expected = answer(func, Vector.from_coo([0, 2, 4], True, size=5))
        with_false = [Vector.from_dense([True, False, True, False, True])]
        with_zero = [Vector.from_coo([0, 2, 4], [0, 1, 5], size=5)]
    else:
        expected = answer(
            func, Vector.from_coo([0, 2], True, size=5), Vector.from_coo([3, 4], True, size=5)
        )
        with_false = [
            Vector.from_dense([True, False, True, False, False]),
            Vector.from_dense([False, False, False, True, True]),
        ]
        with_zero = [
            Vector.from_coo([0, 2], [0, 5], size=5),
            Vector.from_coo([3, 4], [0.0, 5.0], size=5),
        ]
    assert answer(func, *with_false) == expected
    assert answer(func, *with_zero) == expected


@pytest.mark.parametrize("name", TWO_SETS)
def test_the_rest_of_the_nodes_includes_those_that_are_false(name):
    S = Vector.from_dense([True, False, True, False, False])
    rest = Vector.from_coo([1, 3, 4], True, size=5)
    assert answer(TWO_SETS[name], S) == answer(TWO_SETS[name], S, rest)


@pytest.mark.parametrize("dtype", [bool, float, "UINT64", "FC64"])
@pytest.mark.parametrize("weighted", [False, True])
def test_a_volume_has_the_type_of_the_degrees_and_not_of_the_set(dtype, weighted):
    G = ga.Graph.from_networkx(nx.path_graph(4))
    rv = ga.algorithms.volume(G, Vector.from_coo([0, 1], 1, dtype=dtype, size=4), weighted=weighted)
    assert (rv, type(rv)) == (3, int)


COMMUNITIES = {
    "inter_community_edges": 1,
    "intra_community_edges": 2,
    "is_cover": True,
    "is_partition": True,
    "modularity": pytest.approx(1 / 6),
    "overlapping_modularity": pytest.approx(1 / 6),
    "partition_quality": pytest.approx((2 / 3, 5 / 6)),
}


@pytest.mark.parametrize("dtype", [bool, np.uint8, int, float])
@pytest.mark.parametrize("name", COMMUNITIES)
def test_false_or_zero_is_not_in_a_community(name, dtype):
    """The two halves of a path of four nodes."""
    G = ga.Graph.from_networkx(nx.path_graph(4))
    S = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype)
    func = getattr(ga.algorithms, name)
    assert func(G, Matrix.from_dense(S)) == COMMUNITIES[name]
    assert func(G, Matrix.from_dense(S, missing_value=0)) == COMMUNITIES[name]


def test_communities_are_groups_the_other_way_around():
    G = ga.Graph.from_networkx(nx.path_graph(4))
    S = Matrix.from_dense(np.array([[1, 0], [1, 0], [0, 1], [0, 1]], bool))
    forests = ga.algorithms.minimum_spanning_forest_per_group(G, S.T)
    assert forests.isequal(Matrix.from_coo([0, 0, 1, 1], range(4), [0, 0, 2, 2], ncols=4))


def test_a_node_named_zero_times_is_not_covered():
    G = ga.Graph.from_networkx(nx.path_graph(2))
    S = Matrix.from_dense(np.array([[0], [2]]))
    assert not ga.algorithms.is_cover(G, S)
    assert not ga.algorithms.is_partition(G, S)


@pytest.mark.parametrize("dtype", [bool, int])
def test_no_communities(dtype):
    """SuiteSparse:GraphBLAS 10.5 may give each node a sum over no columns."""
    G = ga.Graph.from_coo([0, 1, 2, 2], [1, 2, 0, 2], n=3)
    S = Matrix(dtype, 3, 0)
    assert not ga.is_cover(G, S)
    assert not ga.is_partition(G, S)
    assert ga.inter_community_edges(G, S) == ga.intra_community_edges(G, S) == 0
    assert ga.modularity(G, S) == ga.overlapping_modularity(G, S) == 0


def test_communities_larger_than_their_dtype_can_count():
    G = ga.Graph.from_networkx(nx.path_graph(300))
    S = Matrix.from_dense(np.ones((300, 1), np.uint8))
    assert ga.algorithms.is_partition(G, S)
    assert ga.algorithms.partition_quality(G, S) == pytest.approx((1, 299 / (300 * 299 / 2)))
    # No partition, but the squares of the sums are past 2**63
    S = Matrix.from_dense(np.full((300, 1), 2**31))
    want = ga.algorithms.partition_quality(G, S.dup(float))
    assert ga.algorithms.partition_quality(G, S) == pytest.approx(want)


@pytest.mark.parametrize("name", ONE_SET | TWO_SETS)
def test_a_list_is_not_a_set(name):
    with pytest.raises(TypeError, match="Expected a set of nodes as a Vector"):
        answer((ONE_SET | TWO_SETS)[name], [0, 2])


@pytest.mark.parametrize("dtype", [bool, int])
def test_a_matrix_of_sets(dtype):
    """One answer for each, or an error where there is only one answer."""
    G = ga.Graph.from_networkx(nx.path_graph(5))
    rows = Matrix.from_dense(np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype), missing_value=0)
    columns = rows.T.new()
    for S in [rows, columns.T]:
        nbrs = ga.node_boundary(G, S)
        assert nbrs.isequal(Matrix.from_coo([0, 1, 1], [1, 0, 2], True, ncols=5))
        forests = ga.minimum_spanning_forest_per_group(G, S)
        assert forests.isequal(Matrix.from_coo([0, 1], [0, 1], [0, 1], ncols=5))
        # Together these two reach as many nodes as there are, so they seemed to dominate
        for func in [*ONE_SET.values(), *TWO_SETS.values(), ga.is_connected_dominating_set]:
            if func is not ga.node_boundary:
                with pytest.raises(TypeError, match="Expected a set of nodes as a Vector"):
                    func(G, S)
        with pytest.raises(TypeError, match="Expected a set of nodes as a Vector"):
            ga.cut_size(G, Vector.from_coo([0], True, size=5), S)


@pytest.mark.parametrize("name", ["is_cover", "is_partition", "modularity", "partition_quality"])
def test_a_list_of_sets_is_not_a_matrix(name):
    with pytest.raises(TypeError, match="Expected a node-by-community Matrix"):
        answer(getattr(ga, name), [[0, 1], [2, 3, 4]])
