"""A Matrix is read as a directed graph."""

import pytest
from graphblas import Matrix, Vector

from graphblas_algorithms import DiGraph, Graph, algorithms

S = Vector.from_coo([0, 1], True, size=5)
WEIGHTED = {"is_weighted": True}
CALLS = [
    ("approximate_diameter", (), {}),
    ("boundary_expansion", (S,), {}),
    ("center", (), {}),
    ("closeness_vitality", (), {}),
    ("conductance", (S,), WEIGHTED),
    ("constraint", (), {}),
    ("cut_size", (S,), {}),
    ("cut_size", (S,), WEIGHTED),
    ("diameter", (), {}),
    ("dominating_set", (), {"seed": 0}),
    ("eccentricity", (), {}),
    ("edge_boundary", (S,), {}),
    ("edge_boundary", (S,), WEIGHTED),
    ("edge_expansion", (S,), WEIGHTED),
    ("effective_size", (), {}),
    ("efficiency", (0, 3), {}),
    ("eulerian_circuit", (), {}),
    ("eulerian_path", (), {}),
    ("flow_hierarchy", (), {}),
    ("global_efficiency", (), {}),
    ("harmonic_diameter", (), {}),
    ("has_eulerian_path", (), {}),
    ("is_arborescence", (), {}),
    ("is_branching", (), {}),
    ("is_eulerian", (), {}),
    ("is_forest", (), {}),
    ("is_isolate", (4,), {}),
    ("is_regular", (), {}),
    ("is_semieulerian", (), {}),
    ("is_tournament", (), {}),
    ("is_tree", (), {}),
    ("isolates", (), {}),
    ("mixing_expansion", (S,), WEIGHTED),
    ("moral_graph", (), {}),
    ("mutual_weight", (0, 1), {}),
    ("node_boundary", (S,), {}),
    ("node_expansion", (S,), {}),
    ("normalized_cut_size", (S,), WEIGHTED),
    ("number_of_isolates", (), {}),
    ("number_of_selfloops", (), {}),
    ("number_of_walks", (3,), {}),
    ("overall_reciprocity", (), {}),
    ("periphery", (), {}),
    ("radius", (), {}),
    ("reciprocity", (), {}),
    ("s_metric", (), {}),
    ("score_sequence", (), {}),
    ("simrank_similarity", (), {}),
    ("tournament_matrix", (), {}),
    ("transitive_closure", (), {}),
    ("triadic_census", (), {}),
    ("volume", (S,), {"weighted": True}),
    ("voterank", (), {}),
    ("wiener_index", (), {}),
]
UNDIRECTED = [
    ("gutman_index", (), {}),
    ("hyper_wiener_index", (), {}),
    ("intersection_array", (), {}),
    ("is_distance_regular", (), {}),
    ("is_strongly_regular", (), {}),
    ("local_efficiency", (), {}),
    ("schultz_index", (), {}),
]


def answer(call, G):
    """What `call` returns, in a form that `==` compares."""
    name, args, kwargs = call
    result = getattr(algorithms, name)(G, *args, **kwargs)
    if isinstance(result, Graph):
        result = result.matrix
    if isinstance(result, Matrix):
        return result.shape, result.to_dicts()
    if isinstance(result, Vector):
        return result.size, result.to_dict()
    return result.tolist() if hasattr(result, "tolist") else result


def name_of(call):
    return "-".join([call[0], *call[2]])


@pytest.fixture
def A():
    """Two circuits that meet in node 0, so that each function above has an answer."""
    return Matrix.from_coo([0, 1, 2, 0, 3, 4], [1, 2, 0, 3, 4, 0], [2.0, 3.0, 4.0, 5.0, 6.0, 7.0])


@pytest.mark.parametrize("call", CALLS, ids=name_of)
def test_a_matrix_is_a_directed_graph(call, A):
    expected = answer(call, DiGraph(A))
    assert answer(call, A) == expected
    assert answer(call, A.T.new().T) == expected


@pytest.mark.parametrize("call", UNDIRECTED, ids=name_of)
def test_a_matrix_is_not_an_undirected_graph(call, A):
    for G in [A, DiGraph(A)]:
        with pytest.raises(TypeError, match="Expected an undirected graph"):
            answer(call, G)


def test_transitive_reduction():
    A = Matrix.from_coo([0, 0, 1], [1, 2, 2], [2.0, 3.0, 4.0], nrows=3)
    R = algorithms.transitive_reduction(A)
    assert R.isequal(algorithms.transitive_reduction(DiGraph(A)))
    assert R.to_coo()[0].tolist() == [0, 1]
