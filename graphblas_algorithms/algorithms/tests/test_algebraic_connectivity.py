"""The second smallest eigenvalue of the plain and the normalized Laplacian, by iteration."""

import tracemalloc
from itertools import pairwise

import numpy as np
import pytest
from graphblas import Matrix, binary

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import _elimination, _spectral
from graphblas_algorithms.algorithms.exceptions import (
    ConvergenceFailure,
    NoPath,
    PointlessConcept,
)


def _graph(A):
    rows, cols = np.nonzero(A)
    n = len(A)
    return ga.Graph(Matrix.from_coo(rows, cols, A[rows, cols].astype(float), nrows=n, ncols=n))


def _with_hubs(seed):
    """A random tree in which a few nodes have an edge to most others."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 150))
    num = int(rng.integers(1, 4))
    A = np.zeros((n, n))
    A[:num] = rng.random((num, n)) < 0.7
    A[np.arange(1, n), rng.integers(0, np.arange(1, n))] = 1
    A *= [1, rng.random((n, n)) + 0.01, 10 ** rng.uniform(-2, 2, (n, n))][seed % 3]
    np.fill_diagonal(A, 0)
    return np.maximum(A, A.T)


def _path(n):
    return np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)


def _star(n):
    A = np.zeros((n, n))
    A[0, 1:] = A[1:, 0] = 1
    return A


def _bipartite(n):
    A = np.kron([[0, 1], [1, 0]], np.ones((n, n)))
    return A * (1 + np.add.outer(np.arange(2 * n), np.arange(2 * n)) / n)


GRAPHS = {
    "path": _path(80),
    "ring": _path(60) + np.eye(60, k=59) + np.eye(60, k=-59),  # each value is there twice
    "star": _star(60),  # the value 1 is there 58 times
    "complete": np.ones((30, 30)) - np.eye(30),
    "bipartite": _bipartite(25),  # many values close together
}


def _laplacian(A, normalized):
    d = A.sum(axis=1)
    L = np.diag(d) - A
    return L / np.sqrt(np.outer(d, d)) if normalized else L


def _check(A, normalized, tol=1e-4, **kwargs):
    G = _graph(A)
    kwargs |= {"normalized": normalized, "tol": tol}
    value = ga.algebraic_connectivity(G, **kwargs)
    x = ga.fiedler_vector(G, **kwargs).to_dense()
    L = _laplacian(A, normalized)
    assert value == pytest.approx(np.linalg.eigvalsh(L)[1], rel=1e-6)
    assert np.linalg.norm(x) == pytest.approx(1)
    assert x[0] <= 0
    if not normalized:
        assert x.sum() == pytest.approx(0, abs=1e-9)
    # A hub adds to the error in the equation as many times as it has edges
    assert np.linalg.norm(L @ x - value * x) <= 2 * tol * value * np.sqrt(A.sum(axis=1).max())


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("name", GRAPHS)
def test_small_graphs(name, normalized):
    _check(GRAPHS[name], normalized)


@pytest.mark.parametrize("tol", [1e-4, 1e-8])
@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("name", GRAPHS)
def test_iterations(iterate, name, normalized, tol):
    _check(GRAPHS[name], normalized, tol, seed=0)


@pytest.mark.parametrize("seed", range(30))
def test_iterations_with_hubs(iterate, seed):
    _check(_with_hubs(seed), False, seed=seed)


def test_a_large_graph_with_a_hub():
    """The value is 1, as one node has an edge to all, and the others are not connected without it.

    With the greatest degree in place of `greatest`, the check would take thousands of products.
    """
    n = 20_000
    rng = np.random.default_rng(0)
    rows = np.r_[np.zeros(n - 1, int), rng.integers(0, n, n)]
    cols = np.r_[1:n, rng.integers(0, n, n)]
    A = Matrix.from_coo(rows, cols, 1.0, nrows=n, ncols=n)
    G = ga.Graph(binary.max(A | A.T).new())
    assert ga.algebraic_connectivity(G, max_iter=400, seed=0) == pytest.approx(1, rel=1e-6)


@pytest.mark.parametrize("seed", range(30))
def test_why_the_check_is_enough(seed):
    """If two eigenvalues are below `0.9 * t`, two of the scaled matrix are below `-gap`."""
    A = _with_hubs(seed)
    d = A.sum(axis=1)
    H = _spectral._Laplacian(_graph(A).matrix, d, False)
    value = np.linalg.eigvalsh(_laplacian(A, False))[1]
    for t in value / 0.9 * np.array([1.000001, 1.5, 4, 20]):
        gap = 0.1 * t / H.greatest(t)
        scaled = _laplacian(A, True) - t * np.diag(1 / d)
        assert np.linalg.eigvalsh(scaled)[1] <= -gap + 1e-12


def _look(A, skipped):
    """The check of exact vectors, which take the third eigenvalue for the second if `skipped`."""
    d = A.sum(axis=1)
    values = np.linalg.eigvalsh(_laplacian(A, False))
    t = values[1:][values[1:] > values[1] / 0.9][0] if skipped else values[1]
    scaled = _laplacian(A, True) - t * np.diag(1 / d)
    values, X = np.linalg.eigh(scaled)
    keep = [0, *np.flatnonzero(values > -1e-9)[:5]]
    S = _spectral._Products(Matrix.from_dense(np.eye(len(A)) - scaled))
    gap = 0.1 * t / _spectral._Laplacian(_graph(A).matrix, d, False).greatest(t)
    search = _spectral._Search(len(A), 10**5, np.random.default_rng(0))
    return search.look(S, X[:, keep], values[keep], np.zeros(6), 1, gap, 0, values[0])


@pytest.mark.parametrize("seed", range(9))
def test_the_check_sees_what_was_skipped(seed):
    A = _with_hubs(seed)
    assert _look(A, skipped=False) is None
    assert _look(A, skipped=True) is not None


@pytest.mark.parametrize("seed", range(9))
@pytest.mark.parametrize("skipped", [False, True])
def test_the_check_by_solving_sees_what_was_skipped(seed, skipped):
    A = _with_hubs(seed)
    n = len(A)
    H = _spectral._Laplacian(_graph(A).matrix, A.sum(axis=1), False)
    values, X = np.linalg.eigh(_laplacian(A, False))
    first = 1 + skipped
    values, X = values[first:], X[:, first:]
    assert H.factors.make()
    S = _spectral._Solutions(H, np.full((n, 1), n**-0.5), values[0])
    dense = np.eye(n) - S.times(np.eye(n))
    assert dense == pytest.approx(dense.T, abs=1e-6)
    assert np.linalg.eigvalsh(dense)[-1] < 2 + 1e-6
    assert (X * (dense @ X)).sum(axis=0) == pytest.approx(S.value(values), abs=1e-6)
    search = _spectral._Search(n, 10**5, np.random.default_rng(0))
    gap = S.value(values[0]) - S.value(0.9 * values[0])
    assert gap == pytest.approx(2 / 9)
    missed = search.look(S, X[:, :5], S.value(values[:5]), np.zeros(5), 0, gap, 0, 0)
    assert (missed is not None) == skipped


def test_an_error_is_never_above_nan():
    G = _graph(_path(400))
    with pytest.raises(ValueError, match="tol must not be NaN"):
        ga.algebraic_connectivity(G, tol=np.nan)
    with pytest.raises(ValueError, match="tol must not be NaN"):
        ga.spectral_embedding(G, 2, tol=np.nan)


def test_a_value_that_is_too_large_does_not_pass(monkeypatch):
    monkeypatch.setattr(_spectral, "SMALL", 0)
    monkeypatch.setattr(_spectral, "_AFFORDABLE", 0)
    monkeypatch.setattr(_spectral._Laplacian, "takes_less", lambda *_: False)
    best = _spectral._least_ratio

    def too_large(*args):
        t, y, _ = best(*args)
        return 1.5 * t, y, 0

    G = _graph(_with_hubs(0))
    assert ga.algebraic_connectivity(G, max_iter=2000, seed=0) > 0
    monkeypatch.setattr(_spectral, "_least_ratio", too_large)
    with pytest.raises(ConvergenceFailure):
        ga.algebraic_connectivity(G, max_iter=2000, seed=0)


def test_what_was_skipped_may_be_far_off():
    """Its vector grows by more than a float can hold."""
    size, num, length = 200, 6, 5
    # Paths from a dense part, whose equal values come next, and two nodes that hang by a thread
    A = np.zeros((size + num * length + 2,) * 2)
    A[:size, :size] = 1 - np.eye(size)
    A[size:-2, size:-2] = np.kron(np.eye(num), _path(length))
    for i in range(num):
        A[i, size + i * length] = A[size + i * length, i] = 1
    A[[0, 1, -2, -1], [-2, -1, 0, 1]] = 0.01
    x = _look(A, skipped=True)[:, -1]
    assert np.isfinite(x).all()
    assert np.linalg.norm(x[-2:]) == pytest.approx(np.linalg.norm(x))


def _groups(num, size, bridge, inner=1.0):
    """Groups with many edges in a chain, each with one edge to the next."""
    rng = np.random.default_rng(0)
    A = np.zeros((num * size, num * size))
    for start in range(0, len(A), size):
        A[start : start + size, start : start + size] = inner * (rng.random((size, size)) < 0.4)
    A += inner * np.diag(np.arange(1, len(A)) % size > 0, 1)
    A[np.arange(size - 1, len(A) - 1, size), np.arange(size, len(A), size)] = bridge
    A = np.triu(A, 1)
    return A + A.T


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("bridge", [1e-2, 1e-3, 1e-5])
def test_many_groups_with_few_edges_between_them(iterate, monkeypatch, bridge, normalized):
    A = _groups(10, 40, bridge)
    looked_wide = []
    look = _spectral._Search.look

    def see(self, *args):
        looked_wide.append(self.looked_wide)
        return look(self, *args)

    monkeypatch.setattr(_spectral._Search, "look", see)
    value = ga.algebraic_connectivity(_graph(A), normalized=normalized, seed=0)
    assert value == pytest.approx(np.linalg.eigvalsh(_laplacian(A, normalized))[1], rel=1e-4)
    if iterate == "products" and bridge == 1e-5:  # or they would take tens of thousands
        assert looked_wide[-1]


@pytest.mark.parametrize("normalized", [False, True])
def test_groups_around_one(iterate, normalized):
    """By products it takes many vectors, and soon: with few, too many steps are gone by then."""
    A = _groups(10, 40, 0)
    here, there = np.arange(1, 10), np.arange(40, 400, 40)
    A[here, there] = A[there, here] = 1e-2
    value = ga.algebraic_connectivity(_graph(A), normalized=normalized, seed=0)
    assert value == pytest.approx(np.linalg.eigvalsh(_laplacian(A, normalized))[1], rel=1e-4)


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("spread", [0, 0.02])
def test_more_values_close_together_than_vectors(iterate, spread, normalized):
    """The same group 20 times, each with an edge to one node."""
    num, size = 20, 20
    group = _groups(1, size, 0)
    A = np.zeros((num * size + 1,) * 2)
    A[1:, 1:] = np.kron(np.eye(num), group)
    weights = 1 + spread * np.random.default_rng(0).random(num)
    A[0, 1::size] = A[1::size, 0] = weights
    _check(A, normalized, 1e-8, seed=0)


@pytest.mark.parametrize("ratio", [1e4, 1e8, 1e10, 1e12, 1e18])
@pytest.mark.parametrize("size", [20, 200])
def test_weights_that_are_far_apart(size, ratio):
    """One group at 1 and the other at -1 show that `2 / size` is a bound."""
    value = ga.algebraic_connectivity(_graph(_groups(2, size, 1.0, ratio)), seed=0)
    assert value == pytest.approx(2 / size, rel=3 / size if ratio == 1e4 else 1e-6)


@pytest.mark.parametrize("ratio", [1e27, 1e60])
@pytest.mark.parametrize("size", [3, 20, 200])
def test_weights_that_are_too_far_apart(size, ratio):
    with pytest.raises(ValueError, match="so weak beside the others"):
        ga.algebraic_connectivity(_graph(_groups(2, size, 1.0, ratio)))


def _cube(size, weights):
    """Two of a complete graph, then two of that, and so on, with edges between the same nodes.

    Also returns the smallest eigenvalues of the plain Laplacian, which are sums of `2 * weights`.
    """
    A = 1 - np.eye(size)
    values = np.zeros(1)
    for weight in weights:
        A = np.kron(np.eye(2), A) + np.kron([[0, weight], [weight, 0]], np.eye(len(A)))
        values = np.r_[values, values + 2 * weight]
    return A, np.sort(values)[1:]


# Near 1e-14, the rounding of a dense matrix mixes the vectors
FAR_APART = [
    [1e-9],
    [1e-7, 1e-10, 1e-9],
    [2e-14, 1e-14, 1.4e-14],
    [1e-15, 1e-3],
    [1.0, 1e-6, 1e-19],
]
CLOSE = [1.0001e-9, 1e-9, 1.0002e-9]


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize(
    ("size", "weights"), [(s, w) for s in (20, 60) for w in [*FAR_APART, CLOSE]] + [(260, CLOSE)]
)
def test_groups_that_hang_by_a_thread(size, weights, normalized, monkeypatch):
    monkeypatch.setattr(_spectral, "_AT_ONCE", 10_000)
    A, values = _cube(size, weights)
    G = _graph(A)
    if normalized:
        values /= size - 1 + sum(weights)
        found = ga.spectral_embedding(G, len(values), seed=0)[0].to_dense()
        assert found == pytest.approx(values, rel=1e-7)
    value = ga.algebraic_connectivity(G, normalized=normalized, seed=0)
    assert value == pytest.approx(values[0], rel=1e-7)


def test_many_vectors_beside_a_tiny_value(monkeypatch):
    """Only the tiny ones and some more are found again, and in parts, or it takes much memory."""
    monkeypatch.setattr(_spectral, "_AT_ONCE", 2**16)
    size = 250
    A, small = _cube(size, [1e-8])
    by_edges, nums = _spectral._Laplacian.by_edges, []
    see = lambda self, X: nums.append(X.shape[1]) or by_edges(self, X)  # noqa: E731
    monkeypatch.setattr(_spectral._Laplacian, "by_edges", see)
    G = _graph(A)
    tracemalloc.start()
    try:
        values = ga.spectral_embedding(G, 2 * size - 1)[0].to_dense()
        assert tracemalloc.get_traced_memory()[1] < 2**25
    finally:
        tracemalloc.stop()
    assert nums == [51]
    assert (np.diff(values) >= 0).all()
    expected = np.r_[small, np.full(size - 1, size), np.full(size - 1, size + 2e-8)]
    assert values == pytest.approx(expected / (size - 1 + 1e-8), rel=1e-10)


@pytest.mark.parametrize("k", [1, 119, 359])
@pytest.mark.parametrize("weight", [1e-10, 1e-12, 1e-16])
def test_many_tiny_values(weight, k):
    """From each node of a complete graph hangs a pair of nodes."""
    size = 120
    A = np.zeros((3 * size,) * 2)
    A[:size, :size] = 1 - np.eye(size)
    here = np.arange(size)
    A[here, here + size] = A[here + size, here] = weight
    A[here + size, here + 2 * size] = A[here + 2 * size, here + size] = 1
    values = ga.spectral_embedding(_graph(A), k, seed=0)[0].to_dense()
    # Those vectors are constant on each pair, whose degrees add up to 2, and 0 on other nodes
    assert values[: size - 1] == pytest.approx(weight / 2, rel=1e-7)


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("weights", FAR_APART)
@pytest.mark.parametrize("size", [20, 60])
def test_the_weakest_edges_part_the_graph(size, weights, normalized):
    A, _ = _cube(size, weights)
    x = ga.fiedler_vector(_graph(A), normalized=normalized, seed=0).to_dense()
    side = np.arange(len(A)) // (size * 2 ** np.argmin(weights)) % 2
    assert x * len(A) ** 0.5 == pytest.approx(2 * side - 1, abs=1e-4)


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize(
    ("leaves", "weight"), [(10, 1e-9), (10, 1e-20), (400, 1e-9), (400, 1e-16), (2000, 1e-6)]
)
def test_two_stars_joined_by_a_weak_edge(leaves, weight, normalized):
    """Hubs at `p` and `-p` and leaves at `q` and `-q` leave a matrix of 2 by 2."""
    G = _two_halves(leaves, 0, weight)
    value = ga.algebraic_connectivity(G, weighted=True, normalized=normalized)
    degree = leaves + weight if normalized else 1
    trace, det = (leaves + 2 * weight) / degree + 1, 2 * weight / degree
    assert value == pytest.approx(2 * det / (trace + (trace**2 - 4 * det) ** 0.5), rel=1e-9)


def _two_halves(leaves, length, weight):
    """Two hubs with an edge of this weight between them, each with leaves and a path."""
    half = 1 + leaves + length
    path = np.r_[0, np.arange(leaves + 1, half)]
    rows, cols = np.r_[np.zeros(leaves, int), path[:-1]], np.r_[1 : leaves + 1, path[1:]]
    rows, cols = np.r_[rows, rows + half, 0], np.r_[cols, cols + half, half]
    weights = np.r_[np.ones(len(rows) - 1), weight]
    return ga.Graph(Matrix.from_coo(np.r_[rows, cols], np.r_[cols, rows], np.r_[weights, weights]))


@pytest.mark.parametrize("normalized", [False, True])
def test_a_weak_edge_between_hubs_with_long_paths(normalized):
    """Too many products, and a value that is far below the rounding of the hubs' degree."""
    size, weight = 1200, 1e-7
    G = _two_halves(size, size, weight)
    value = ga.algebraic_connectivity(G, weighted=True, normalized=normalized, seed=0)
    # Its vector is 1 on one half and -1 on the other, but for a part of about `weight * size`
    assert value == pytest.approx(2 * weight / (4 * size if normalized else 2 * size + 1), rel=1e-3)


@pytest.mark.parametrize("normalized", [False, True])
def test_the_sum_over_the_edges_of_a_hub_is_rounded(normalized):
    """It adds up to some hundred times the rounding of one number, if it goes one way."""
    size = 30_000
    options = {"weighted": True, "normalized": normalized, "seed": 0}
    value = ga.algebraic_connectivity(_two_halves(size, 0, 1e-5), **options)
    assert value == pytest.approx(2e-5 / (2 * size if normalized else size + 1), rel=1e-4)
    with pytest.raises(ValueError, match="so weak beside the others"):
        ga.algebraic_connectivity(_two_halves(size, 0, 1e-8), **options)


def test_a_long_path():
    """It would take 200,000 products."""
    n = 50_000
    rows, cols = np.arange(n - 1), np.arange(1, n)
    G = ga.Graph(Matrix.from_coo(np.r_[rows, cols], np.r_[cols, rows], 1.0))
    value = ga.algebraic_connectivity(G, tol=1e-8, seed=0)
    assert value == pytest.approx(2 - 2 * np.cos(np.pi / n), rel=1e-6)
    x = ga.fiedler_vector(G, seed=0).to_dense()
    expected = np.cos(np.pi * (np.arange(n) + 0.5) / n) * (2 / n) ** 0.5
    assert min(abs(x - expected).max(), abs(x + expected).max()) < 1e-6


def test_many_values_that_are_nearly_the_same():
    """Paths of slightly different weights around a node, for which 1,000 solutions do not do."""
    num, length = 20, 101
    weights = 1 + 1e-4 * np.random.default_rng(0).random(num)
    nodes = 1 + np.arange(num * length).reshape(num, length)
    before = np.column_stack([np.zeros(num, int), nodes[:, :-1]])
    G = ga.Graph.from_coo(before.ravel(), nodes.ravel(), np.repeat(weights, length))
    value = ga.algebraic_connectivity(G, tol=1e-8, seed=0)
    # Without the row and column of that node, each path has values of its own. The smallest of all
    # is at most the value looked for, and the next is at least that (Cauchy).
    least, second = np.sort(weights)[:2] * (2 - 2 * np.cos(np.pi / (2 * length + 1)))
    assert least * (1 - 1e-7) <= value <= second * (1 + 1e-7)


@pytest.mark.parametrize("normalized", [False, True])
def test_a_graph_of_moderate_size_has_an_answer(monkeypatch, normalized):
    monkeypatch.setattr(_spectral, "_MOST_SOLUTIONS", 1)
    A = _groups(2, 160, 1e-7)
    _check(A, normalized, max_iter=10)
    monkeypatch.setattr(_spectral, "_AFFORDABLE", 300)
    with pytest.raises(ConvergenceFailure):
        ga.algebraic_connectivity(_graph(A), normalized=normalized, max_iter=10)


@pytest.mark.parametrize("normalized", [False, True])
def test_a_path_with_a_weak_link(normalized):
    A = _path(400)
    A[100, 101] = A[101, 100] = 1e-7
    _check(A, normalized, max_iter=10)


def test_what_is_worth_a_factorization():
    def takes_less(A, steps):
        d = A.reduce_rowwise().new().to_dense()
        return _spectral._Laplacian(A, d, False).takes_less(steps)

    path = _graph(_path(500)).matrix
    assert takes_less(path, np.inf)
    assert not takes_less(path, 1)
    n = 20_000
    rng = np.random.default_rng(0)
    rows, cols = np.r_[1:n, rng.integers(0, n, 3 * n)], np.r_[: n - 1, rng.integers(0, n, 3 * n)]
    A = Matrix.from_coo(rows, cols, 1.0, nrows=n, ncols=n)
    assert not takes_less(binary.max(A | A.T).new(), np.inf)


@pytest.mark.parametrize("error", [RuntimeError, MemoryError])
@pytest.mark.parametrize("n", [1000, 2500])  # the dense matrix is the last resort of the first
def test_products_if_the_factors_fail(n, error, monkeypatch):
    G = ga.Graph.from_coo(np.arange(n - 1), np.arange(1, n))
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise error

    monkeypatch.setattr(_elimination, "splu", fail)
    value = 4 * np.sin(np.pi / 2 / n) ** 2
    assert ga.algebraic_connectivity(G, max_iter=10**5, seed=0) == pytest.approx(value, rel=1e-3)
    assert len(calls) == 1
    calls.clear()
    values, _vectors = ga.spectral_embedding(G, 1, max_iter=10**5, seed=0)
    assert values.to_dense()[0] == pytest.approx(1 - np.cos(np.pi / (n - 1)), rel=1e-3)
    assert len(calls) == 1


def test_many_equal_values_are_not_worth_a_factorization(monkeypatch):
    """The factors are small, but it takes few products, or many solutions."""
    monkeypatch.setattr(_spectral, "_by_solving", None)
    i, j = np.meshgrid(np.arange(10), np.arange(10, 5010))
    assert ga.algebraic_connectivity(ga.Graph.from_coo(i.ravel(), j.ravel())) == pytest.approx(10)
    rim = np.arange(1, 5000)
    wheel = ga.Graph.from_coo(np.r_[0 * rim, rim], np.r_[rim, rim[1:], 1])
    expected = 3 - 2 * np.cos(2 * np.pi / len(rim))
    assert ga.algebraic_connectivity(wheel) == pytest.approx(expected, rel=1e-3)


def test_weights():
    A = _with_hubs(1)
    G = _graph(A)
    ones = _graph(A > 0)
    value = ga.algebraic_connectivity(G)
    assert ga.algebraic_connectivity(G, weighted=False) == pytest.approx(
        ga.algebraic_connectivity(ones)
    )
    huge = _graph(A * 1e300)
    assert ga.algebraic_connectivity(huge) == pytest.approx(value * 1e300)
    expected = ga.algebraic_connectivity(G, normalized=True)
    result = ga.algebraic_connectivity(huge, normalized=True)
    assert result == pytest.approx(expected)
    loops = _graph(A + np.diag(np.arange(len(A))))
    for normalized in (False, True):
        x = ga.fiedler_vector(G, normalized=normalized)
        assert x.isclose(ga.fiedler_vector(loops, normalized=normalized))
    with pytest.raises(ValueError, match="must not be negative"):
        ga.fiedler_vector(_graph(-A))


def test_graphs_in_parts():
    A = np.zeros((7, 7))
    A[1:4, 1:4] = _path(3)
    A[4:6, 4:6] = _path(2)
    G = _graph(A)
    assert ga.algebraic_connectivity(G) == 0
    for func in (ga.fiedler_vector, ga.spectral_bisection):
        with pytest.raises(NoPath, match="not connected"):
            func(G)
    order = ga.spectral_ordering(G)
    assert order in ([0, 1, 2, 3, 4, 5, 6], [0, 3, 2, 1, 4, 5, 6])
    assert ga.spectral_ordering(ga.Graph(Matrix(bool, 0, 0))) == []
    for func in (ga.algebraic_connectivity, ga.fiedler_vector, ga.spectral_bisection):
        for n in (0, 1):
            with pytest.raises(PointlessConcept, match="at least two nodes"):
                func(ga.Graph(Matrix(bool, n, n)))


def test_ordering_has_labels():
    G = ga.Graph.from_edges(["bob", "ann", "cat"], ["cat", "bob", "dan"])
    assert ga.spectral_ordering(G) in (["ann", "bob", "cat", "dan"], ["dan", "cat", "bob", "ann"])


def test_edges_of_weight_0_do_not_connect():
    rows, cols = [0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]
    G = ga.Graph(Matrix.from_coo(rows, cols, [1.0, 1, 0, 0, 1, 1]))
    assert ga.algebraic_connectivity(G, weighted=False) > 0
    assert ga.algebraic_connectivity(G) == 0
    with pytest.raises(NoPath, match="weight 0 counts as none"):
        ga.fiedler_vector(G)


def test_ordering_adds_both_directions():
    # Along a path, from node 0, with a weak edge that would close it
    names = [3, 0, 4, 1, 5, 2]
    A = np.zeros((6, 6))
    for i, (u, v) in enumerate(pairwise(names)):
        A[(u, v) if i % 2 else (v, u)] = 1
    A[names[0], names[-1]] = A[names[-1], names[0]] = 1e-3
    G = ga.DiGraph(Matrix.from_dense(A, missing_value=0))
    order = ga.spectral_ordering(G)
    assert order in (names, names[::-1])
    both = ga.Graph(Matrix.from_dense(A + A.T, missing_value=0))
    assert ga.spectral_ordering(both) == order


def test_bisection():
    size = 200
    A = np.kron(np.eye(2), np.ones((size, size)) - np.eye(size))
    A[0, size] = A[size, 0] = 1
    G = _graph(A)
    part = ga.spectral_bisection(G, seed=0)
    assert part.dtype == bool
    assert part.to_dense().tolist() == [False] * size + [True] * size
    assert ga.cut_size(G, part) == 1


@pytest.mark.parametrize("normalized", [False, True])
def test_says_when_it_did_not_get_there(normalized):
    n = 20_000
    rng = np.random.default_rng(0)
    rows, cols = np.r_[1:n, rng.integers(0, n, 3 * n)], np.r_[: n - 1, rng.integers(0, n, 3 * n)]
    A = Matrix.from_coo(rows, cols, 1.0, nrows=n, ncols=n)
    G = ga.Graph(binary.max(A | A.T).new())  # too large to factorize
    kwargs = {"normalized": normalized, "max_iter": 20, "seed": 0}
    with pytest.raises(ConvergenceFailure, match="raise max_iter") as info:
        ga.algebraic_connectivity(G, **kwargs)
    assert info.value.result > 0
    with pytest.raises(ConvergenceFailure, match="raise max_iter") as info:
        ga.fiedler_vector(G, **kwargs)
    assert info.value.result.size == n
    with pytest.raises(ConvergenceFailure, match="raise max_iter"):
        ga.spectral_ordering(G, **kwargs)


@pytest.mark.parametrize("normalized", [False, True])
def test_says_when_more_iterations_do_not_help(monkeypatch, normalized):
    monkeypatch.setattr(_spectral, "SMALL", 0)
    monkeypatch.setattr(_spectral, "_AFFORDABLE", 0)
    monkeypatch.setattr(_spectral._Laplacian, "takes_less", lambda *_: False)
    monkeypatch.setattr(_spectral._Laplacian, "rounding", -1)  # so that it must meet `tol`
    G = _graph(_with_hubs(0))
    kwargs = {"normalized": normalized, "tol": 1e-300, "max_iter": 10**6, "seed": 0}
    with pytest.raises(ConvergenceFailure, match="Take a larger `tol`") as info:
        ga.algebraic_connectivity(G, **kwargs)
    spectrum = ga.normalized_laplacian_spectrum if normalized else ga.laplacian_spectrum
    assert info.value.result == pytest.approx(spectrum(G)[1])
