from itertools import chain, combinations

import numpy as np
import pytest
from graphblas import Matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

import graphblas_algorithms as ga


def least_weight(dense, terminals):
    """The least weight of a tree that joins `terminals`: try every set of nodes it could have."""
    others = [i for i in range(len(dense)) if i not in terminals]
    best = np.inf
    for more in chain.from_iterable(combinations(others, k) for k in range(len(others) + 1)):
        nodes = [*terminals, *more]
        part = dense[np.ix_(nodes, nodes)]
        if connected_components(part, directed=False)[0] == 1:
            best = min(best, minimum_spanning_tree(part).sum())
    return best


def check(T, terminals, n):
    """`T` is a tree with all of `terminals`, and each leaf is one of them."""
    pattern = T.to_dense(0) != 0
    assert (pattern == pattern.T).all()
    nodes = np.flatnonzero(pattern.any(axis=0))
    assert set(terminals) <= set(nodes)
    assert T.nvals == 2 * (len(nodes) - 1)
    assert connected_components(pattern)[0] == n - len(nodes) + 1
    assert set(np.flatnonzero(pattern.sum(axis=0) == 1)) <= set(terminals)


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("dtype", [int, float])
def test_at_most_twice_the_least_weight(weighted, dtype):
    rng = np.random.default_rng(1)
    for _ in range(25):
        n = int(rng.integers(3, 9))
        dense = np.triu(rng.integers(1, 10, (n, n)) * (rng.random((n, n)) < 0.3)).astype(dtype)
        dense[np.arange(n - 1), np.arange(1, n)] = rng.integers(1, 10, n - 1)  # connected
        dense = np.maximum(dense, dense.T)
        G = ga.Graph(Matrix.from_dense(dense, missing_value=0))
        k = int(rng.integers(2, min(n, 5) + 1))
        terminals = rng.choice(n, k, replace=False).tolist()
        T = ga.steiner_tree(G, terminals, weighted=weighted)
        check(T, terminals, n)
        if not weighted:
            dense = (dense != 0).astype(int)
        values = T.to_dense(0)
        assert (values[values != 0] == dense[values != 0]).all()
        np.fill_diagonal(dense, 0)
        least = least_weight(dense, terminals)
        assert least <= values.sum() / 2 <= 2 * (1 - 1 / k) * least


def test_through_other_nodes():
    G = ga.Graph.from_edges(
        ["a", "b", "c", "a", "b"], ["hub", "hub", "hub", "b", "c"], [2, 2, 2, 9, 9]
    )
    T = ga.steiner_tree(G, ["a", "b", "c"])
    assert T.nvals == 6
    assert T.to_dense(0).sum() == 12
    assert ga.steiner_tree(G, G.list_to_vector(["a", "b", "c"])).isequal(T)
    assert ga.steiner_tree(G, ["a", "b", "a"], weighted=False).nvals == 2


def test_components():
    G = ga.Graph.from_coo([0, 1, 3, 4], [1, 2, 4, 5], [1.0, 2.0, 3.0, 4.0], n=7)
    for terminals, edges in [([], 0), ([1], 0), ([6, 0], 0), ([0, 2, 5], 2), ([0, 1, 3, 5, 6], 3)]:
        T = ga.steiner_tree(G, terminals)
        assert (T.shape, T.nvals) == ((7, 7), 2 * edges)


def test_unusual_weights():
    nan, inf = np.nan, np.inf
    source, target = [0, 1, 0, 2], [1, 2, 2, 3]
    G = ga.Graph.from_coo(source, target, [1.0, 1.0, nan, 5.0])
    assert ga.steiner_tree(G, [0, 2]).to_dense(0).sum() == 4  # not the edge of NaN
    assert ga.steiner_tree(G, [0, 2], weighted=False).nvals == 2
    G = ga.Graph.from_coo([0, 1, 2], [1, 2, 3], [1.0, nan, 5.0])
    assert ga.steiner_tree(G, [0, 1, 3]).nvals == 2  # only an edge of NaN leads to 3
    G = ga.Graph.from_coo(source, target, [0.0, 0.0, 1.0, 0.0])
    assert ga.steiner_tree(G, [0, 2, 3]).nvals == 6
    G = ga.Graph.from_coo(source, target, [inf, 1.0, inf, 1.0])
    assert ga.steiner_tree(G, [0, 3]).nvals in {4, 6}  # by either edge of inf
    G = ga.Graph.from_coo(source, target, [1.0, -1.0, 1.0, 1.0])
    with pytest.raises(ga.exceptions.Unbounded):
        ga.steiner_tree(G, [0, 3])
    big = np.array([200, 200, 255, 200], np.uint8)
    assert ga.steiner_tree(ga.Graph.from_coo(source, target, big), [0, 3]).nvals == 4


def test_a_long_path():
    n = 100_000
    G = ga.Graph.from_coo(np.arange(n - 1), np.arange(1, n), np.arange(1.0, n))
    assert ga.steiner_tree(G, [10, 20, n - 11]).nvals == 2 * (n - 21)
