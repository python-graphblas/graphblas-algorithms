"""What has no meaning on a directed graph says so, rather than answer or never return."""

import numpy as np
import pytest
from graphblas import Matrix, Vector, binary

import graphblas_algorithms as ga
from graphblas_algorithms import DiGraph, Graph, algorithms

PAIR = np.array([0]), np.array([2])
ONE_COMMUNITY = Matrix.from_coo([0, 1, 2], [0, 0, 0], 1)

CALLS = {
    "adamic_adar_index": PAIR,
    "algebraic_connectivity": (),
    "articulation_points": (),
    "bethe_hessian_matrix": (),
    "biconnected_component_edges": (),
    "biconnected_components": (),
    "bridges": (),
    "butterflies": (),
    "classify_nodes": (Vector.from_coo([0], [1], size=3),),
    "common_neighbor_centrality": PAIR,
    "connected_components": (),
    "cycle_basis": (),
    "edge_triangles": (),
    "fiedler_vector": (),
    "generalized_degree": (),
    "girth": (),
    "graphlet_counts": (),
    "gutman_index": (),
    "hyper_wiener_index": (),
    "intersection_array": (),
    "is_biconnected": (),
    "is_connected": (),
    "is_distance_regular": (),
    "is_k_regular": (1,),
    "is_strongly_regular": (),
    "k_truss": (3,),
    "laplacian_centrality": (),
    "local_cluster": ([0], 2),
    "local_efficiency": (),
    "local_bridges": (),
    "maximal_independent_set": (),
    "maximal_matching": (),
    "maximum_spanning_forest": (),
    "minimum_spanning_forest": (),
    "minimum_spanning_forest_per_group": (Matrix.from_coo([0], [0], True, ncols=3),),
    "node_connected_component": (0,),
    "number_connected_components": (),
    "overlapping_modularity": (ONE_COMMUNITY,),
    "preferential_attachment": PAIR,
    "ra_index_soundarajan_hopcroft": (*PAIR, Matrix(bool, 3, 3)),
    "resource_allocation_index": PAIR,
    "rich_club_coefficient": (),
    "robins_alexander_clustering": (),
    "schultz_index": (),
    "single_triangle": (0,),
    "spectral_bisection": (),
    "spectral_embedding": (1,),
    "total_triangles": (),
    "triangle_centrality": (),
    "triangles": (),
    "truss_number": (),
}


@pytest.mark.parametrize("name", CALLS)
def test_undirected_only(name):
    def call(G):
        func = getattr(ga, name, None) or getattr(algorithms.bipartite, name)
        result = func(G, *CALLS[name])
        return list(result) if name == "connected_components" else result

    A = Matrix.from_coo([0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1], 1)
    call(Graph(A))
    for G in [A, A.T, DiGraph(A)]:
        with pytest.raises(TypeError, match="Expected an undirected graph"):
            call(G)


def test_the_error_says_how_to_make_the_graph_undirected():
    G = DiGraph.from_edges(["a", "b"], ["b", "a"], [100, 120])
    with pytest.raises(TypeError, match=r"G\.to_undirected\(\).*one-way.*binary\.min.*plus"):
        ga.bridges(G)
    assert G.to_undirected(dup_op=binary.min)["a"]["b"] == {"weight": 100}
    assert G.to_undirected(dup_op=binary.plus)["a"]["b"] == {"weight": 220}


def test_a_modularity_matrix_of_either_kind_of_graph():
    A = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], [3, 3, 1, 1])
    expected = np.array([[-9, 12, -3], [12, -16, 4], [-3, 4, -1]]) / 8
    for G in [Graph(A), DiGraph(A), A]:
        np.testing.assert_allclose(ga.modularity_matrix(G).to_dense(0), expected)
    one_way = Matrix.from_coo([0, 0, 1], [1, 2, 2], [3, 1, 2], nrows=3, ncols=3)
    expected = np.array([[0, 1, -1], [0, -1, 1], [0, 0, 0]])
    for G in [DiGraph(one_way), one_way, one_way.T.new().T]:
        np.testing.assert_allclose(ga.modularity_matrix(G).to_dense(0), expected, atol=1e-15)


def test_a_directed_graph_where_the_answer_has_a_meaning():
    G = DiGraph(Matrix.from_coo([0, 1, 2], [1, 2, 3], 1, nrows=4, ncols=4))
    assert ga.global_efficiency(G) == pytest.approx((3 + 2 / 2 + 1 / 3) / 12)
    # The same rounds as without directions
    assert ga.onion_layers(G).to_dense().tolist() == [1, 2, 2, 1]
    # Nodes 0 and 1 share the successor 2, and nodes 2 and 3 only the predecessor 0
    G = DiGraph(Matrix.from_coo([0, 0, 1], [2, 3, 2], 1, nrows=4, ncols=4))
    within = ga.edges_within(G, Vector.from_dense([1, 1, 1, 1]))
    for u, v, shared, union in [
        ([0, 2], [1, 3], [1, 0], [2, 1]),
        (0, [1, 2, 3], [1, 0, 0], [2, 2, 2]),
    ]:
        shared = np.array(shared)
        assert ga.jaccard_coefficient(G, u, v).tolist() == (shared / union).tolist()
        assert ga.cn_soundarajan_hopcroft(G, u, v, within).tolist() == (2 * shared).tolist()
        assert ga.within_inter_cluster(G, u, v, within, 0.5).tolist() == (2 * shared).tolist()


def test_is_triad_reads_a_matrix_as_directed():
    A = Matrix.from_coo([0, 1], [1, 2], 1, nrows=3, ncols=3)
    assert algorithms.is_triad(A)
    assert algorithms.is_triad(DiGraph(A))
    assert not algorithms.is_triad(Graph(A.ewise_add(A.T).new()))
