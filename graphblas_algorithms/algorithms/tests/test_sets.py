import networkx as nx
import pytest
from graphblas import Vector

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
