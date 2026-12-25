import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.components import _labels


@pytest.fixture(params=["small", "large"])
def as_if(request, monkeypatch):
    """Small graphs take another way than large ones. Here they take both."""
    if request.param == "large":
        monkeypatch.setattr(_labels, "_FEW_ENTRIES", 0)
        monkeypatch.setattr(_labels, "_BLOCK", 7)


@pytest.mark.usefixtures("as_if")
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("m", [0, 40, 70])
@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_a_label_is_the_smallest_row_of_the_component(cls, m, seed):
    n = 60
    rng = np.random.default_rng(seed)
    source, target = rng.integers(0, n, (2, m))  # self-loops, isolated nodes, a few larger parts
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


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
@pytest.mark.parametrize("step", [1, 2, -3, 50_000])
def test_long_paths(cls, step):
    """The way up to a root goes through many nodes, near and far."""
    n = 100_000
    ids = np.arange(n - abs(step))
    ends = [ids, ids + abs(step)]
    G = cls.from_coo(*(ends if step > 0 else ends[::-1]), n=n)
    assert np.array_equal(ga.component_labels(G).to_dense(), np.arange(n) % abs(step))


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
@pytest.mark.parametrize("m", [0, 1, 1000, 20_000, 45_000, 60_000])
def test_most_nodes_have_no_edge(cls, m):
    n = 100_000
    source, target = np.random.default_rng(m).integers(0, n, (2, m))
    edges = csr_array((np.ones(m), (source, target)), shape=(n, n))
    _, number = connected_components(edges, directed=False)
    first = np.unique(number, return_index=True)[1]
    labels = ga.component_labels(cls.from_coo(source, target, n=n))
    assert np.array_equal(labels.to_dense(), first[number])


@pytest.mark.parametrize("stored", ["by_row", "by_col"])
@pytest.mark.parametrize("share", [0.01, 1])
@pytest.mark.parametrize("directed", [False, True])
def test_two_groups(directed, share, stored):
    """The nodes of two groups in random order, with all edges in a group or some of them."""
    rng = np.random.default_rng(0)
    group = rng.integers(0, 2, 2000)
    edges = (group == group[:, None]) & (rng.random((2000, 2000)) < share)
    A = Matrix.from_dense(edges if directed else edges | edges.T, missing_value=False)
    A.ss.config["format"] = stored
    assert A.ss.format == ("cs" if share < 1 else "bitmap") + stored[3]
    labels = _labels.weak_component_labels(A, directed=directed)
    assert np.array_equal(labels, np.array([np.argmax(group == 0), np.argmax(group == 1)])[group])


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


@pytest.mark.usefixtures("as_if")
def test_a_matrix_is_read_both_ways_and_its_values_are_not_read():
    A = Matrix.from_coo([2, 3], [1, 3], [0.0, float("nan")], nrows=4, ncols=4)
    assert ga.component_labels(A).to_dense().tolist() == [0, 1, 1, 3]
    assert ga.component_labels(A.dup(bool)).to_dense().tolist() == [0, 1, 1, 3]


def test_labels_are_row_numbers_not_node_labels():
    G = ga.Graph.from_coo([1], [2], id_to_key=["ada", "bo", "cy"])
    labels = ga.component_labels(G)
    assert G.vector_to_dict(labels) == {"ada": 0, "bo": 1, "cy": 1}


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
