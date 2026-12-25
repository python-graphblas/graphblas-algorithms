"""A dense matrix of all nodes that cannot fit in memory raises MemoryError before it is made."""

import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import _chunks

# The bytes for each pair of nodes
OF_THE_LIBRARY = {
    "adjacency_spectrum": 16,
    "all_pairs_effective_resistance": 8,
    "bethe_hessian_spectrum": 16,
    "communicability_betweenness_centrality": 52,
    "directed_modularity_matrix": 16,
    "effective_graph_resistance": 8,
    "floyd_warshall_predecessor_and_distance": 24,
    "google_matrix": 16,
    "kemeny_constant": 8,
    "laplacian_spectrum": 16,
    "modularity_matrix": 16,
    "modularity_spectrum": 16,
    "normalized_laplacian_spectrum": 16,
    "number_of_spanning_trees": 16,
}
OF_A_DIRECTED_GRAPH = {
    "directed_laplacian_matrix": 52,
    "floyd_warshall_predecessor_and_distance": 24,
    "google_matrix": 16,
    "magnetic_spectrum": 32,
    "modularity_matrix": 16,
}
OF_NETWORKX = {
    "adjacency_spectrum": 16,
    "bethe_hessian_spectrum": 16,
    "floyd_warshall_numpy": 16,
    "floyd_warshall_predecessor_and_distance": 24,
    "google_matrix": 16,
    "laplacian_spectrum": 16,
    "modularity_matrix": 16,
    "modularity_spectrum": 16,
    "normalized_laplacian_spectrum": 16,
    "number_of_spanning_trees": 16,
    "to_numpy_array": 8,
    "to_pandas_adjacency": 8,
}


def _check(func, size, monkeypatch, cls=ga.Graph):
    """It answers for 100 nodes in a memory that is just enough for them, and refuses 101."""
    monkeypatch.setattr(_chunks, "_memory", lambda: size * 100**2)
    for n in [100, 101]:
        i = np.arange(n)
        G = cls.from_coo(i, np.roll(i, 1))
        if n == 100:
            func(G)
        else:
            with pytest.raises(MemoryError, match="A dense matrix of 101 by 101"):
                func(G)


@pytest.mark.parametrize(("name", "size"), OF_THE_LIBRARY.items())
def test_library(name, size, monkeypatch):
    _check(getattr(ga, name, None) or getattr(ga.linalg, name), size, monkeypatch)


@pytest.mark.parametrize(("name", "size"), OF_A_DIRECTED_GRAPH.items())
def test_library_directed(name, size, monkeypatch):
    options = {"walk_type": "pagerank"} if name == "directed_laplacian_matrix" else {}
    func = getattr(ga, name, None) or getattr(ga.linalg, name)
    _check(lambda G: func(G, **options), size, monkeypatch, ga.DiGraph)


@pytest.mark.parametrize(("name", "size"), OF_NETWORKX.items())
def test_networkx(name, size, monkeypatch):
    nx = pytest.importorskip("networkx")
    if name == "to_pandas_adjacency":
        pytest.importorskip("pandas")
    _check(getattr(nx, name), size, monkeypatch)


def test_negative_weights_take_more(monkeypatch):
    """A determinant needs more arrays."""

    def count(G):
        return ga.number_of_spanning_trees(G.with_matrix(-1.0 * G.matrix), weighted=True)

    _check(count, 32, monkeypatch)


def test_only_what_is_there_counts(monkeypatch):
    """The columns of the nodes to start again at, the nodes that have edges, and one side."""
    monkeypatch.setattr(_chunks, "_memory", lambda: 16 * 101)
    i = np.arange(100)
    G = ga.Graph.from_coo(i, i + 1)
    assert ga.google_matrix(G, personalization=G.list_to_vector([0])).ncols == 101
    assert ga.modularity_matrix(ga.Graph.from_coo([0], [1], n=101)).nvals == 4
    star = ga.Graph.from_coo(np.zeros(100, int), i + 1)
    assert ga.bipartite.minimum_weight_full_matching(star, [0]).nvals == 2
    with pytest.raises(MemoryError, match="A dense matrix of 51 by 50"):
        ga.bipartite.minimum_weight_full_matching(G, range(0, 101, 2))


def test_types_of_another_size(monkeypatch):
    nx = pytest.importorskip("networkx")
    _check(lambda G: nx.to_numpy_array(G, dtype=np.int8), 1, monkeypatch)
    _check(lambda G: nx.to_numpy_array(G, nonedge=1j), 16, monkeypatch)


def test_values_of_a_node_attribute(monkeypatch):
    """There may be as many as nodes."""
    nx = pytest.importorskip("networkx")

    def mixing(G, mapping=None):
        G = ga.Graph.from_networkx(nx.cycle_graph(len(G)))
        nx.set_node_attributes(G, dict(enumerate(range(len(G)))), "place")
        return nx.attribute_mixing_matrix(G, "place", mapping=mapping)

    _check(mixing, 16, monkeypatch)
    with pytest.raises(MemoryError, match="A dense matrix of 200 by 200"):
        mixing(range(50), {i: i for i in range(200)})
    # Values that `mapping` leaves out take none
    assert mixing(range(200), {0: 0, 1: 1}).shape == (2, 2)
