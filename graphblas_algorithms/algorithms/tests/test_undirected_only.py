"""What has no meaning on a directed graph says so, rather than answer or never return."""

import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms import DiGraph, Graph, algorithms

PAIR = np.array([0]), np.array([2])
ONE_COMMUNITY = Matrix.from_coo([0, 1, 2], [0, 0, 0], 1)
NO_EDGES = Matrix(bool, 3, 3)

CALLS = {
    "adamic_adar_index": PAIR,
    "articulation_points": (),
    "bethe_hessian_matrix": (),
    "biconnected_component_edges": (),
    "biconnected_components": (),
    "bridges": (),
    "cn_soundarajan_hopcroft": (*PAIR, NO_EDGES),
    "common_neighbor_centrality": PAIR,
    "connected_components": (),
    "edge_triangles": (),
    "generalized_degree": (),
    "girth": (),
    "gutman_index": (),
    "hyper_wiener_index": (),
    "intersection_array": (),
    "is_biconnected": (),
    "is_connected": (),
    "is_distance_regular": (),
    "is_k_regular": (1,),
    "is_strongly_regular": (),
    "jaccard_coefficient": PAIR,
    "k_truss": (3,),
    "laplacian_centrality": (),
    "local_bridges": (),
    "local_efficiency": (),
    "maximal_independent_set": (),
    "maximum_spanning_forest": (),
    "minimum_spanning_forest": (),
    "minimum_spanning_forests": (Matrix.from_coo([0], [0], True, ncols=3),),
    "modularity_matrix": (),
    "node_connected_component": (0,),
    "number_connected_components": (),
    "overlapping_modularity": (ONE_COMMUNITY,),
    "preferential_attachment": PAIR,
    "ra_index_soundarajan_hopcroft": (*PAIR, NO_EDGES),
    "resource_allocation_index": PAIR,
    "rich_club_coefficient": (),
    "schultz_index": (),
    "single_triangle": (0,),
    "total_triangles": (),
    "triangle_centrality": (),
    "triangles": (),
    "truss_number": (),
    "within_inter_cluster": (*PAIR, NO_EDGES),
}


@pytest.mark.parametrize("name", CALLS)
def test_undirected_only(name):
    def call(G):
        result = getattr(ga, name)(G, *CALLS[name])
        return list(result) if name == "connected_components" else result

    A = Matrix.from_coo([0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1], 1)
    call(Graph(A))
    for G in [A, A.T, DiGraph(A)]:
        with pytest.raises(TypeError, match="Expected an undirected graph"):
            call(G)


def test_modularity_matrix_names_the_directed_one():
    with pytest.raises(TypeError, match="there is directed_modularity_matrix"):
        ga.modularity_matrix(DiGraph(Matrix.from_coo([0], [1], 1, nrows=2, ncols=2)))


def test_a_directed_graph_where_the_answer_has_a_meaning():
    G = DiGraph(Matrix.from_coo([0, 1, 2], [1, 2, 3], 1, nrows=4, ncols=4))
    assert ga.global_efficiency(G) == pytest.approx((3 + 2 / 2 + 1 / 3) / 12)
    # The same rounds as without directions
    assert ga.onion_layers(G).to_dense().tolist() == [1, 2, 2, 1]


def test_is_triad_reads_a_matrix_as_directed():
    A = Matrix.from_coo([0, 1], [1, 2], 1, nrows=3, ncols=3)
    assert algorithms.is_triad(A)
    assert algorithms.is_triad(DiGraph(A))
    assert not algorithms.is_triad(Graph(A.ewise_add(A.T).new()))


def test_a_graph_without_a_weight_has_weights_of_1():
    rows, cols = [0, 1, 0, 2, 1, 2, 2, 3], [1, 0, 2, 0, 2, 1, 3, 2]
    G = Graph(Matrix.from_coo(rows, cols, [5, 5, 1, 1, 2, 2, 7, 7]), weight=None)
    ones = Graph(Matrix.from_coo(rows, cols, 1))
    assert algorithms.laplacian_centrality(G).isclose(algorithms.laplacian_centrality(ones))
    for func in [algorithms.minimum_spanning_forest, algorithms.maximum_spanning_forest]:
        assert func(G).isequal(func(ones))
    expected = algorithms.triangles(ones, weighted=True)
    assert algorithms.triangles(G, weighted=True).isclose(expected)
