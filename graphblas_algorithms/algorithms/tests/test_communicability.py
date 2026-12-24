import math

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import _chunks, communicability_alg

TERMS = 150


def exact(A):
    """`exp(A)` times the factorial of `TERMS`, from the numbers of walks, in Python's integers."""
    walks = np.eye(len(A), dtype=int).astype(object)
    total = 0 * walks
    for k in range(TERMS + 1):
        total = total + walks * (math.factorial(TERMS) // math.factorial(k))
        walks = walks.dot(A)
    return total


def exact_betweenness(A):
    """By the definition: the share of the walks that is gone without the edges of the node."""
    n = len(A)
    total = exact(A)
    shares = []
    for r in range(n):
        others = np.arange(n) != r
        without = exact(A * np.outer(others, others))
        pairs = (total > 0) & np.outer(others, others) & ~np.eye(n, dtype=bool)
        shares.append(sum((total - without)[pairs] / total[pairs]) / ((n - 1) * (n - 2)))
    return shares


def dense(n, edges):
    A = np.zeros((n, n), int).astype(object)
    for u, v in edges:
        A[u, v] = A[v, u] = 1
    return A


def _path(n, start=0):
    return [(i, i + 1) for i in range(start, start + n - 1)]


def _complete(n, start=0):
    return [(i, j) for i in range(start, start + n) for j in range(start, i)]


rng = np.random.default_rng(1)
GRAPHS = {
    "path": dense(25, _path(25)),
    "complete": dense(18, _complete(18)),
    "star": dense(20, [(0, i) for i in range(1, 20)]),
    "lollipop": dense(20, _complete(12) + _path(9, 11)),
    "parts": dense(14, [*_complete(6), *_path(5, 7), (13, 13)]),  # also a node without edges
    "random": dense(20, rng.integers(0, 20, (35, 2))),  # with self-loops
}


@pytest.mark.parametrize("small", [0, 1000])  # by GraphBLAS, or NumPy
@pytest.mark.parametrize("name", GRAPHS)
def test_every_entry_has_its_digits(name, small, monkeypatch):
    """The small ones too, and what no walk joins is exactly 0. Eigenvalues give neither."""
    monkeypatch.setattr(communicability_alg, "_SMALL", small)
    monkeypatch.setattr(communicability_alg, "_SPARSE", 1)
    A = GRAPHS[name]
    G = ga.Graph.from_dense(A.astype(float), missing_value=0)
    expected = (exact(A) / math.factorial(TERMS)).astype(float)
    result = ga.communicability(G)
    assert result.nvals == np.count_nonzero(expected)
    result = result.to_dense(0)
    assert (result == result.T).all()
    np.testing.assert_allclose(result, expected, rtol=1e-12)

    centrality = ga.subgraph_centrality(G)
    np.testing.assert_allclose(centrality.to_dense(), expected.diagonal(), rtol=1e-12)
    assert ga.estrada_index(G) == pytest.approx(expected.trace(), rel=1e-12)
    normalized = ga.subgraph_centrality(G, normalized=True).to_dense()
    greatest = np.linalg.eigvalsh(A.astype(float))[-1]
    np.testing.assert_allclose(normalized, expected.diagonal() / np.exp(greatest), rtol=1e-12)

    result = ga.communicability_betweenness_centrality(G).to_dense()
    np.testing.assert_allclose(result, exact_betweenness(A), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n", range(3))
def test_the_smallest_graphs(n):
    G = ga.Graph.from_coo([], [], n=n)
    result = ga.communicability(G)
    assert result.nvals == n
    assert result.to_dense(0).tolist() == np.eye(n).tolist()
    assert ga.subgraph_centrality(G).to_dense().tolist() == [1] * n
    assert ga.subgraph_centrality(G, normalized=True).to_dense().tolist() == [1] * n
    assert ga.estrada_index(G) == n
    assert ga.communicability_betweenness_centrality(G).to_dense().tolist() == [0] * n
    if n == 2:
        G = ga.Graph.from_coo([0], [1])
        assert ga.communicability_betweenness_centrality(G).to_dense().tolist() == [0, 0]


def test_values_are_not_used():
    G = ga.Graph.from_coo([0, 1, 1], [1, 2, 3], [0.0, -5.0, np.nan])
    H = ga.Graph.from_coo([0, 1, 1], [1, 2, 3])
    for func in [
        ga.communicability,
        ga.communicability_betweenness_centrality,
        ga.subgraph_centrality,
    ]:
        assert func(G).isequal(func(H))


def test_numbers_that_are_too_large_for_a_float():
    n = 730
    A = np.ones((n, n), bool)
    np.fill_diagonal(A, False)
    A[0] = A[:, 0] = False  # a node without edges, for which NetworkX has NaN
    G = ga.Graph.from_dense(A, missing_value=False)
    for func in [
        ga.communicability,
        ga.communicability_betweenness_centrality,
        ga.subgraph_centrality,
    ]:
        with pytest.raises(OverflowError, match="normalized=True"):
            func(G)
    assert ga.estrada_index(G) == np.inf
    result = ga.subgraph_centrality(G, normalized=True).to_dense()
    np.testing.assert_allclose(result[1:], 1 / (n - 1), rtol=1e-10)
    assert result[0] == pytest.approx(np.exp(-(n - 2.0)), rel=1e-10, abs=0)


def test_nodes_that_are_far_apart():
    n = 150
    G = ga.Graph.from_coo(range(n - 1), range(1, n))
    result = ga.communicability(G).to_dense(0)
    # One walk of the shortest length, and `n - 2` nodes where a longer one can turn back
    assert result[0, -1] == pytest.approx(1 / math.factorial(n - 1), rel=0.01, abs=0)
    shares = ga.communicability_betweenness_centrality(G).to_dense()
    np.testing.assert_allclose(shares, shares[::-1], rtol=1e-10)
    G = ga.Graph.from_coo(range(2 * n), range(1, 2 * n + 1))
    assert ga.communicability(G).nvals < len(G) ** 2
    with pytest.raises(ValueError, match="160 edges apart"):
        ga.communicability_betweenness_centrality(G)


def test_a_large_clique_with_a_long_tail():
    """On the way to them, the numbers for its far end are less than a float can hold."""
    size, tail = 200, 160
    G = ga.Graph.from_dense(nx.to_numpy_array(nx.lollipop_graph(size, tail)), missing_value=0)
    result = ga.communicability(G).to_dense()[-1, size - 2 :]
    np.testing.assert_allclose(result, _from_the_far_end(size, tail), rtol=1e-10)


def _from_the_far_end(size, tail):
    """The exact numbers between the end of a clique's tail and all kinds of nodes.

    These are one node of the clique, the one with the tail, and each of the tail.
    """
    # Those of walks, times 2**4000 over the factorial of their length
    walks = np.zeros(tail + 2, object)
    walks[-1] = 2**4000
    total = 0 * walks
    for k in range(1, 1500):
        total = total + walks
        step = np.r_[0, walks[:-1]] + np.r_[walks[1:], 0]
        step[0] += (size - 2) * walks[0]
        step[1] += (size - 2) * walks[0]
        walks = step // k
    return (total / 2**4000).astype(float)


def test_what_a_float_holds_with_fewer_digits():
    """Numbers below 2.2e-308 would be off by up to 3 percent here, so there are none."""
    G = ga.Graph.from_networkx(nx.path_graph(178))
    result = ga.communicability(G)
    rows, cols, _ = result.to_coo(values=False)
    assert np.abs(rows.astype(int) - cols.astype(int)).max() == 170
    expected = _from_the_far_end(2, 176)
    assert 0 < expected[0] < 2.2e-308
    expected[expected < 1e-307] = 0
    np.testing.assert_allclose(result.to_dense(0)[-1], expected, rtol=1e-12)
    with pytest.raises(ValueError, match="160 edges apart"):
        ga.communicability_betweenness_centrality(G)


def test_betweenness_of_large_cliques_far_apart():
    """Beside numbers that were found by the definition, with 1,500 bits."""
    expected = [0.46115717187497296, 0.4125101526339866, 0.47951293238666676]
    G = nx.barbell_graph(100, 150)
    result = ga.communicability_betweenness_centrality(ga.Graph.from_networkx(G)).to_dense()
    np.testing.assert_allclose(result[[99, 100, 138]], expected, rtol=1e-10)
    np.testing.assert_allclose(result, result[::-1], rtol=1e-10)
    G = ga.Graph.from_networkx(nx.lollipop_graph(400, 120))
    with pytest.raises(ValueError, match="differs by more than a float can hold"):
        ga.communicability_betweenness_centrality(G)


def test_a_graph_that_does_not_fit(monkeypatch):
    monkeypatch.setattr(_chunks, "_memory", lambda: 52 * 100**2)
    for n, fits in [(100, True), (101, False), (150, False)]:
        G = ga.Graph.from_coo(range(n - 1), range(1, n))
        if n < 150:
            ga.communicability(G)
        if fits:
            ga.communicability_betweenness_centrality(G)
            continue
        with pytest.raises(MemoryError, match=f"A dense matrix of {n} by {n}"):
            ga.communicability_betweenness_centrality(G)
        if n == 150:
            for func in [ga.communicability, ga.subgraph_centrality, ga.estrada_index]:
                with pytest.raises(MemoryError, match="A dense matrix of 150 by 150"):
                    func(G)
