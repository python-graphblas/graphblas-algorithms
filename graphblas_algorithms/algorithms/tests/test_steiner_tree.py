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
    assert len(T) == n
    T = T.matrix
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
        values = T.matrix.to_dense(0)
        assert (values[values != 0] == dense[values != 0]).all()  # also if they are not used
        if not weighted:
            dense, values = (dense != 0).astype(int), (values != 0).astype(int)
        np.fill_diagonal(dense, 0)
        least = least_weight(dense, terminals)
        assert least <= values.sum() / 2 <= 2 * (1 - 1 / k) * least


def test_through_other_nodes():
    one, other = ["a", "b", "c", "a", "b", "c"], ["hub", "hub", "hub", "b", "c", "far"]
    G = ga.Graph.from_edges(one, other, [2, 2, 2, 9, 9, 1])
    T = ga.steiner_tree(G, ["a", "b", "c"])
    assert list(T) == list(G)
    assert {frozenset(edge) for edge in T.edges} == {frozenset([x, "hub"]) for x in "abc"}
    assert T.size("weight") == 6
    assert set(T.edge_subgraph(T.edges)) == {"a", "b", "c", "hub"}
    assert ga.steiner_tree(G, G.list_to_vector(["a", "b", "c"])).matrix.isequal(T.matrix)
    # Its edges as if the weights were 1, and the weights that they have
    T = ga.steiner_tree(G, ["a", "b", "a"], weighted=False)
    assert (T.number_of_edges(), T.size("weight")) == (1, 9)


def test_components():
    G = ga.Graph.from_coo([0, 1, 3, 4], [1, 2, 4, 5], [1.0, 2.0, 3.0, 4.0], n=7)
    for terminals, edges in [([], 0), ([1], 0), ([6, 0], 0), ([0, 2, 5], 2), ([0, 1, 3, 5, 6], 3)]:
        T = ga.steiner_tree(G, terminals)
        assert (len(T), T.number_of_edges()) == (7, edges)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_unusual_weights():
    def edges(source, target, weights, terminals, **kwargs):
        G = ga.Graph.from_coo(source, target, weights)
        return sorted(ga.steiner_tree(G, terminals, **kwargs).edges)

    nan, inf = np.nan, np.inf
    source, target = [0, 1, 0, 2], [1, 2, 2, 3]
    # Not by the edge of NaN, unless the weights are not used
    assert edges(source, target, [1.0, 1.0, nan, 5.0], [0, 2]) == [(0, 1), (1, 2)]
    assert edges(source, target, [1.0, 1.0, nan, 5.0], [0, 2], weighted=False) == [(0, 2)]
    assert edges([0, 1, 2], [1, 2, 3], [1.0, nan, 5.0], [0, 1, 3]) == [(0, 1)]
    zeros = edges(source, target, [0.0, 0.0, 1.0, 0.0], [0, 2, 3])
    assert zeros == [(0, 1), (1, 2), (2, 3)]
    assert (2, 3) in edges(source, target, [inf, 1.0, inf, 1.0], [0, 3])  # by either edge of inf
    assert edges([0, 1, 2], [1, 2, 3], [inf, -inf, inf], [0, 3]) == [(0, 1), (1, 2), (2, 3)]
    with pytest.raises(ga.exceptions.Unbounded):
        edges(source, target, [1.0, -1.0, 1.0, 1.0], [0, 3])
    narrow = np.array([200, 200, 255, 200], np.uint8)
    assert edges(source, target, narrow, [0, 3]) == [(0, 2), (2, 3)]


def test_a_long_path():
    n = 100_000
    G = ga.Graph.from_coo(np.arange(n - 1), np.arange(1, n), np.arange(1.0, n))
    assert ga.steiner_tree(G, [10, 20, n - 11]).number_of_edges() == n - 21
