import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_a_label_is_the_smallest_row_of_the_component(cls, seed):
    n = 60
    rng = np.random.default_rng(seed)
    source, target = rng.integers(0, n, (2, 40))  # self-loops, isolated nodes, a few larger parts
    G = cls.from_coo(source, target, n=n)
    H = nx.Graph(zip(source.tolist(), target.tolist(), strict=True))
    H.add_nodes_from(range(n))
    labels = ga.component_labels(G)
    assert labels.dtype == int
    assert labels.nvals == n
    expected = np.empty(n, int)
    for component in nx.connected_components(H):
        expected[list(component)] = min(component)
    assert labels.to_dense().tolist() == expected.tolist()


@pytest.mark.parametrize("seed", range(5))
def test_strong_components(seed):
    n = 60
    source, target = np.random.default_rng(seed).integers(0, n, (2, 90))
    G = ga.DiGraph.from_coo(source, target, n=n)
    H = nx.DiGraph(zip(source.tolist(), target.tolist(), strict=True))
    H.add_nodes_from(range(n))
    expected = np.empty(n, int)
    for component in nx.strongly_connected_components(H):
        expected[list(component)] = min(component)
    assert ga.component_labels(G, strong=True).to_dense().tolist() == expected.tolist()
    U = G.to_undirected()
    assert ga.component_labels(U, strong=True).isequal(ga.component_labels(U))


def test_a_matrix_is_read_both_ways_and_its_values_are_not_read():
    A = Matrix.from_coo([2, 3], [1, 3], [0.0, float("nan")], nrows=4, ncols=4)
    assert ga.component_labels(A).to_dense().tolist() == [0, 1, 1, 3]
    assert ga.component_labels(A.dup(bool)).to_dense().tolist() == [0, 1, 1, 3]


def test_labels_are_row_numbers_not_node_labels():
    G = ga.Graph.from_coo([1], [2], id_to_key=["ada", "bo", "cy"])
    labels = ga.component_labels(G)
    assert G.vector_to_dict(labels) == {"ada": 0, "bo": 1, "cy": 1}


def test_no_nodes():
    assert ga.component_labels(Matrix(float, 0, 0)).size == 0


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_a_result_is_the_callers_to_change(cls):
    """The graph keeps the labels, and answers later questions with them."""
    G = cls.from_coo([0, 1, 3], [1, 2, 4], n=5)
    labels = ga.component_labels(G)
    labels[:] = 7
    components = ga.connected_components if cls is ga.Graph else ga.weakly_connected_components
    next(components(G)).clear()
    assert ga.component_labels(G).to_dense().tolist() == [0, 0, 0, 3, 3]
    assert list(components(G)) == [{0, 1, 2}, {3, 4}]
    assert ga.is_forest(G)
    assert not ga.is_tree(G)
    if cls is ga.Graph:
        assert ga.cycle_basis(G) == []
        assert ga.cycle_basis(G, root=2) == []
        assert ga.component_labels(G).to_dense().tolist() == [0, 0, 0, 3, 3]
