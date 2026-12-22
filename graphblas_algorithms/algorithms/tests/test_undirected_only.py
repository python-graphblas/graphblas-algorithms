"""What has no meaning on a directed graph says so, rather than answer or never return."""

import pytest
from graphblas import Matrix

from graphblas_algorithms import DiGraph, Graph, algorithms

CALLS = {
    "articulation_points": (),
    "biconnected_component_edges": (),
    "biconnected_components": (),
    "bridges": (),
    "connected_components": (),
    "edge_triangles": (),
    "generalized_degree": (),
    "girth": (),
    "is_biconnected": (),
    "is_connected": (),
    "is_k_regular": (1,),
    "k_truss": (3,),
    "laplacian_centrality": (),
    "local_bridges": (),
    "maximal_independent_set": (),
    "maximum_spanning_forest": (),
    "minimum_spanning_forest": (),
    "minimum_spanning_forests": (Matrix.from_coo([0], [0], True, ncols=3),),
    "node_connected_component": (0,),
    "number_connected_components": (),
    "rich_club_coefficient": (),
    "total_triangles": (),
    "triangle_centrality": (),
    "triangles": (),
    "truss_number": (),
}


@pytest.mark.parametrize("name", CALLS)
def test_undirected_only(name):
    def call(G):
        result = getattr(algorithms, name)(G, *CALLS[name])
        return list(result) if name == "connected_components" else result

    A = Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], 1)
    call(Graph(A))
    for G in [A, A.T, DiGraph(A)]:
        with pytest.raises(TypeError, match="Expected an undirected graph"):
            call(G)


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
