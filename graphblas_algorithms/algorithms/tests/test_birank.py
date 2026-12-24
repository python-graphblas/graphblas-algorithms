import numpy as np
import pytest
from graphblas import Matrix, Vector

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.bipartite import birank
from graphblas_algorithms.algorithms.exceptions import ConvergenceFailure

N, TOP = 11, [9, 0, 4, 7]
OTHERS = [i for i in range(N) if i not in TOP]


def _graph(seed=0, cls=ga.Graph):
    """A random graph of two sides, and edges within them. Node 10 has no edge."""
    rng = np.random.default_rng(seed)
    A = np.triu(rng.integers(0, 4, (N, N)) * rng.integers(0, 2, (N, N)), 1).astype(float)
    A[:, 10] = 0
    if cls is ga.Graph:
        A += A.T
    else:
        A += np.tril(rng.integers(0, 3, (N, N)), -1)
        A[10] = 0
    return cls(Matrix.from_dense(A, missing_value=0)), A


def _exact(A, alpha, beta, known):
    """The solution of the two equations in the paper, in which directions do not matter."""
    W = (A + A.T)[np.ix_(OTHERS, TOP)]
    a, b = W.sum(axis=1), W.sum(axis=0)
    S = W / np.sqrt(np.outer(np.where(a, a, 1), np.where(b, b, 1)))
    M = np.block([[np.zeros((4, 4)), alpha * S.T], [beta * S, np.zeros((7, 7))]])
    given = np.concatenate([(1 - alpha) * known[TOP], (1 - beta) * known[OTHERS]])
    x = np.empty(N)
    x[TOP + OTHERS] = np.linalg.solve(np.eye(N) - M, given)
    return x


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
@pytest.mark.parametrize("seed", range(5))
def test_birank_solves_its_equations(seed, cls):
    G, A = _graph(seed, cls)
    if cls is ga.Graph:
        A = A / 2  # `_exact` adds up the two directions
    known = np.random.default_rng(seed).integers(0, 3, N) * 100.0
    vector = Vector.from_dense(known, missing_value=0)
    for alpha, beta in [(0.3, 0.9), (1, 0.5), (0, 1), (0, 0)]:
        x = birank(G, TOP, alpha=alpha, beta=beta, personalization=vector, tol=1e-14)
        np.testing.assert_allclose(x.to_dense(), _exact(A, alpha, beta, known), rtol=1e-11)


def test_the_side_that_is_known_keeps_some_of_it():
    """The defaults: 0.8 where `personalization` has a value other than 0, and else 1."""
    G, A = _graph()
    for nodes, alpha, beta in [([0], 0.8, 1), ([1], 1, 0.8), ([0, 1], 0.8, 0.8)]:
        known = np.isin(np.arange(N), nodes)
        want = _exact(A / 2, alpha, beta, known)
        for values in [known, known * 1, known * 1.0]:
            for vector in [Vector.from_dense(values), Vector.from_dense(values, missing_value=0)]:
                x = birank(G, TOP, personalization=vector, tol=1e-14)
                np.testing.assert_allclose(x.to_dense(), want, rtol=1e-11)


def test_without_personalization_it_tells_the_degrees():
    G = ga.Graph.from_coo([0, 0, 1, 1, 2], [3, 4, 4, 5, 5], [1.0, 2, 3, 4, 5])
    x = birank(G, [0, 1, 2], tol=1e-14).to_dense()
    root = np.sqrt([3, 7, 5, 1, 5, 9])
    np.testing.assert_allclose(x[:3], root[:3] / root[:3].sum(), rtol=1e-12)
    np.testing.assert_allclose(x[3:], root[3:] / root[3:].sum(), rtol=1e-12)
    for nothing in [Vector(float, 6), Vector.from_dense([0] * 6)]:
        same = birank(G, [0, 1, 2], personalization=nothing, tol=1e-14)
        np.testing.assert_allclose(same.to_dense(), x)


@pytest.mark.parametrize("tol", [1e-3, 1e-9])
@pytest.mark.parametrize("scale", [1e-9, 1, 1e9])
@pytest.mark.parametrize("copies", [1, 20])
def test_tol_is_a_share_of_each_side(copies, scale, tol):
    """So it means the same for a graph of any size, and for ranks on any scale."""
    G, A = _graph()
    known = np.array([1.0, 2] + [0] * 9)
    many = ga.Graph(Vector.from_dense(np.ones(copies)).diag().kronecker(G.matrix).new())
    nodes = [node + N * k for k in range(copies) for node in TOP]
    vector = Vector.from_dense(np.tile(scale * known, copies))
    x = birank(many, nodes, personalization=vector, tol=tol).to_dense()[:N] / scale
    want = _exact(A / 2, 0.8, 0.8, known)
    for side in [TOP, OTHERS]:
        # Of the error 0.64 is left after each step, so it can be 0.64 / 0.36 times the last change
        error = np.abs(x - want)[side].sum() / want[side].sum()
        assert 0.5 * tol < error < 2 * tol


def test_what_nothing_given_reaches_has_no_rank():
    """It is 0 at once. Ranks that begin as 1 / n and shrink never change by a small share."""
    edges = ["ann", "bob", "bob", "cat"], ["tea", "tea", "cup", "pan"]
    G = ga.Graph.from_edges(*edges, nodes=["ann", "bob", "cat", "eve", "tea", "cup", "pan", "jug"])
    products = ["tea", "cup", "pan", "jug"]
    for known, reached in [
        ({"jug": 1}, {"jug"}),
        ({"eve": 1}, {"eve"}),
        ({"jug": 1, "eve": 1}, {"jug", "eve"}),
        ({"tea": 1}, {"ann", "bob", "tea", "cup"}),
        ({"cat": 1, "jug": 1}, {"cat", "pan", "jug"}),
    ]:
        x = birank(G, products, personalization=G.dict_to_vector(known), max_iter=100)
        assert {node for node, rank in G.vector_to_dict(x).items() if rank != 0} == reached
    assert birank(G, products, alpha=0.5).to_dense().tolist() == [0] * 8  # nothing is given


def test_a_failure_carries_the_last_ranks_and_no_tol_returns_them():
    G, _ = _graph()
    with pytest.raises(ConvergenceFailure, match="did not converge in 3 iterations") as info:
        birank(G, TOP, max_iter=3)
    assert info.value.change > 0
    assert info.value.result.isequal(birank(G, TOP, tol=None, max_iter=3))


def test_no_edge_between_the_sides():
    G = ga.Graph.from_coo([0], [1], 1, n=4)
    assert birank(G, [0, 1]).to_dense().tolist() == [0] * 4
    known = Vector.from_coo([1, 2], [5, 10], size=4)
    x = birank(G, [0, 1], personalization=known)
    np.testing.assert_allclose(x.to_dense(), [0, 1, 2, 0])


def test_what_is_refused():
    G, _ = _graph()
    for nodes in [[], range(N)]:
        with pytest.raises(ValueError, match="Each side of the graph needs a node"):
            birank(G, nodes)
    for name in ["alpha", "beta"]:
        for value in [-0.1, 1.1, np.nan]:
            with pytest.raises(ValueError, match=f"{name} must be from 0 to 1; got {value}"):
                birank(G, TOP, **{name: value})
    with pytest.raises(ValueError, match="personalization must not be negative"):
        birank(G, TOP, personalization=Vector.from_coo([1], [-1], size=N))
    with pytest.raises(ValueError, match="weights must not be negative"):
        birank(ga.Graph.from_coo([0], [1], -1.0), [0])
