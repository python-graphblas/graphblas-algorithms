"""spectral_embedding against all eigenvalues of the dense matrix, and its check of itself."""

import numpy as np
import pytest
from graphblas import Matrix, binary

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import _chunks, _spectral
from graphblas_algorithms.algorithms.exceptions import ConvergenceFailure, NoPath

BY_SOLVING = _spectral._by_solving  # before a test replaces it


def _graph(rows, cols, vals=1.0):
    n = max(np.max(rows), np.max(cols)) + 1
    vals = np.broadcast_to(vals, len(rows)).astype(float)
    A = Matrix.from_coo(rows, cols, vals, nrows=n, ncols=n)
    return ga.Graph(binary.max(A | A.T).new())


def _grid(size):
    ids = np.arange(size * size).reshape(size, size)
    rows = np.concatenate([ids[:, :-1].ravel(), ids[:-1].ravel()])
    return _graph(rows, np.concatenate([ids[:, 1:].ravel(), ids[1:].ravel()]))


def _two_groups(size):
    """Complete graphs with one edge between them."""
    u, v = np.triu_indices(size, 1)
    return _graph(np.r_[u, u + size, 0], np.r_[v, v + size, size])


def _star_of_paths(num, length):
    ids = 1 + np.arange(num * length).reshape(num, length)
    rows = np.r_[np.zeros(num, int), ids[:, :-1].ravel()]
    return _graph(rows, np.r_[ids[:, 0], ids[:, 1:].ravel()])


def _weighted(n):
    rng = np.random.default_rng(0)
    rows = np.r_[1:n, rng.integers(0, n, n)]
    cols = np.r_[rng.integers(0, np.arange(1, n)), rng.integers(0, n, n)]
    pairs = np.unique(np.sort([rows, cols], axis=0), axis=1)  # with some self-loops
    return _graph(*pairs, 10 ** rng.uniform(-3, 3, pairs.shape[1]))


GRAPHS = {
    "grid": _grid(12),  # most values are there twice
    "path": _graph(np.arange(99), np.arange(1, 100)),
    "star": _graph(np.zeros(80, int), np.arange(1, 81)),
    "two groups": _two_groups(40),
    "star of paths": _star_of_paths(30, 6),  # the smallest value 29 times, and then others
    "weighted": _weighted(150),
}


def _dense(G):
    """The degrees and the normalized Laplacian."""
    A = G.matrix.to_dense(0.0)
    d = A.sum(axis=1)
    return d, np.eye(len(d)) - A / np.sqrt(np.outer(d, d))


def _check(G, k, values, vectors):
    d, L = _dense(G)
    values, Y = values.to_dense(), vectors.to_dense()
    assert Y.shape == (len(G), k)
    assert values == pytest.approx(np.linalg.eigvalsh(L)[1 : k + 1], rel=1e-6, abs=1e-13)
    assert d @ Y / d.sum() == pytest.approx(np.zeros(k), abs=1e-8)
    assert Y.T @ (d[:, None] * Y) / d.sum() == pytest.approx(np.eye(k), abs=1e-8)
    X = Y * np.sqrt(d / d.sum())[:, None]
    assert (np.linalg.norm(L @ X - X * values, axis=0) <= 1.01e-4 * values + 1e-13).all()


@pytest.mark.parametrize("k", [1, 2, 7])
@pytest.mark.parametrize("name", GRAPHS)
def test_small_graphs(name, k):
    _check(GRAPHS[name], k, *ga.spectral_embedding(GRAPHS[name], k))


@pytest.mark.parametrize("k", [1, 2, 7])
@pytest.mark.parametrize("name", GRAPHS)
def test_iterations(iterate, name, k):
    _check(GRAPHS[name], k, *ga.spectral_embedding(GRAPHS[name], k, seed=k))


def test_equal_values_of_a_large_graph():
    # A square grid whose sides are joined. SciPy's eigsh with a tolerance above 0 finds too few of
    # the four that are smallest.
    size, k = 60, 6
    ids = np.arange(size * size).reshape(size, size)
    cols = np.concatenate([np.roll(ids, 1, axis=axis).ravel() for axis in (0, 1)])
    values, vectors = ga.spectral_embedding(_graph(np.tile(ids.ravel(), 2), cols), k, seed=0)
    waves = np.cos(2 * np.pi * np.arange(size) / size)
    expected = np.sort(1 - np.add.outer(waves, waves).ravel() / 2)[1 : k + 1]
    assert values.to_dense() == pytest.approx(expected, rel=1e-6)
    Y = vectors.to_dense()
    assert Y.T @ Y / size**2 == pytest.approx(np.eye(k), abs=1e-9)


@pytest.mark.parametrize("check", [True, False])
@pytest.mark.parametrize("name", ["grid", "path", "two groups", "weighted"])
def test_finds_what_it_missed(monkeypatch, name, check):
    """The first vector is kept from the iterations until the check sees that it is missing."""
    monkeypatch.setattr(_spectral, "SMALL", 0)
    monkeypatch.setattr(_spectral._Laplacian, "takes_less", lambda *_: False)
    monkeypatch.setattr(_spectral, "_AFFORDABLE", 0)
    G = GRAPHS[name]
    hidden = np.linalg.eigh(_dense(G)[1])[1][:, 1:2]
    chebyshev, orthonormal = _spectral._chebyshev, _spectral._orthonormal
    checks = []

    def without(X):
        return X if checks else np.linalg.qr(X - hidden @ (hidden.T @ X))[0]

    def see(S, X, top, degree, lowest, found):
        X = chebyshev(S, X, top, degree, lowest, found)
        if found.shape[1] == 1:
            return without(X)
        checks.append(degree)
        return X if check else 0 * X

    monkeypatch.setattr(_spectral, "_chebyshev", see)
    monkeypatch.setattr(_spectral, "_orthonormal", lambda *args: without(orthonormal(*args)))
    k = 3
    values, vectors = ga.spectral_embedding(G, k, seed=0)
    if check:
        assert len(checks) > 1
        _check(G, k, values, vectors)
    else:  # the check is what makes it right
        true = np.linalg.eigvalsh(_dense(G)[1])[1 : k + 1]
        assert values.to_dense() != pytest.approx(true, rel=1e-3)


def test_weights_count_only_if_asked_and_in_proportion():
    G = GRAPHS["weighted"]
    plain = ga.spectral_embedding(G, 2, weighted=False)[0]
    ones = ga.Graph(G.matrix.apply(binary.pair, 1).new())
    assert plain.isclose(ga.spectral_embedding(ones, 2)[0])
    values = ga.spectral_embedding(G, 2)[0]
    assert not plain.isclose(values, rel_tol=0.01)
    huge = ga.Graph((G.matrix * 1e305).new())  # a sum of these is infinite
    assert values.isclose(ga.spectral_embedding(huge, 2)[0], rel_tol=1e-9)


def test_says_when_it_did_not_get_there():
    n = 20_000
    rng = np.random.default_rng(0)
    edges = np.c_[np.r_[1:n, rng.integers(0, n, 3 * n)], np.r_[: n - 1, rng.integers(0, n, 3 * n)]]
    G = _graph(*np.unique(edges, axis=0).T)
    with pytest.raises(ConvergenceFailure, match=r"in 20 iterations.* raise max_iter") as info:
        ga.spectral_embedding(G, 2, max_iter=20, seed=0)
    values, vectors = info.value.result
    assert values.size == 2
    assert vectors.shape == (n, 2)


@pytest.mark.parametrize("k", [1, 3, 19, 25])
def test_more_equal_values_than_vectors(iterate, k):
    G = _star_of_paths(20, 20)  # with 19 of them
    _check(G, k, *ga.spectral_embedding(G, k, seed=0))


@pytest.mark.parametrize("bridge", [1e-2, 1e-5])
def test_many_groups_with_few_edges_between_them(iterate, bridge):
    num, size = 10, 40
    u, v = np.triu_indices(size, 1)
    keep = (np.random.default_rng(0).random(len(u)) < 0.3) | (v == u + 1)
    starts = size * np.arange(num)[:, None]
    rows, cols = ((starts + ids[keep]).ravel() for ids in (u, v))
    first = np.arange(num - 1) * size
    vals = np.r_[np.ones(len(rows)), np.full(num - 1, bridge)]
    G = _graph(np.r_[rows, first], np.r_[cols, first + size + 1], vals)
    _check(G, 2, *ga.spectral_embedding(G, 2, seed=0))


@pytest.mark.parametrize("small", [1e-4, 1e-8, 1e-10, 1e-20])
def test_parts_that_are_all_but_separate(iterate, small, monkeypatch):
    """Right, or an error if rounding hides the value."""
    u, v = np.triu_indices(40, 1)
    G = _graph(np.r_[u, u + 40, 0], np.r_[v, v + 40, 40], np.r_[np.ones(2 * len(u)), small])
    if small < 1e-9:
        with pytest.raises(ValueError, match="so weak beside the others"):
            ga.spectral_embedding(G, 1, seed=0)
        return
    if small < 1e-4:
        # Solving alone may stall here, by the signs that LAPACK gives to eigenvectors
        monkeypatch.setattr(_spectral, "_by_solving", BY_SOLVING)
    values, vectors = ga.spectral_embedding(G, 1, seed=0)
    assert values[0].value == pytest.approx(2 * small / (39 * 40), rel=1e-3)
    x = vectors.to_dense()[:, 0]
    assert x * np.sign(x[0]) == pytest.approx(np.repeat([1, -1], 40), abs=1e-3)


def test_not_connected():
    edges = [0, 1, 2], [1, 2, 3]
    G = _graph(*edges, [1, 0, 1])
    assert ga.spectral_embedding(G, 1, weighted=False)[0].size == 1
    with pytest.raises(NoPath, match="weight 0 counts as none"):
        ga.spectral_embedding(G, 1)
    with pytest.raises(NoPath, match="not connected"):
        ga.spectral_embedding(ga.Graph(Matrix(bool, 3, 3)), 1)


def test_a_weight_too_small_beside_the_others():
    """It is 0 as a share of the greatest."""
    with pytest.raises(NoPath, match="weight 0 counts as none"):
        ga.spectral_embedding(_graph([0, 1, 2], [1, 2, 3], [1e300, 1e-300, 1e300]), 1)


@pytest.mark.parametrize(
    ("vals", "message"),
    [
        (-1, "must not be negative"),
        (np.nan, "must be finite"),
        (np.inf, "must be finite"),
    ],
)
def test_weights_without_a_meaning(vals, message):
    G = _graph([0, 1, 2], [1, 2, 3], [1, 1, vals])
    with pytest.raises(ValueError, match=message):
        ga.spectral_embedding(G, 1)
    assert ga.spectral_embedding(G, 1, weighted=False)[0].size == 1


def test_k():
    G = GRAPHS["path"]
    for k in (0, -1, 100):
        with pytest.raises(ValueError, match="less than the number of nodes, 100"):
            ga.spectral_embedding(G, k)
    _check(G, 99, *ga.spectral_embedding(G, 99))
    with pytest.raises(ValueError, match="less than the number of nodes, 1"):
        ga.spectral_embedding(ga.Graph(Matrix(bool, 1, 1)), 1)
    with pytest.raises(TypeError):
        ga.spectral_embedding(G, 1.5)


def test_all_vectors_of_a_large_graph_do_not_fit(monkeypatch):
    G = _graph(range(400), range(1, 401))
    monkeypatch.setattr(_chunks, "_memory", lambda: 8 * 400**2)
    ga.spectral_embedding(G, 2)
    with pytest.raises(MemoryError, match="A dense matrix of 401 by 401"):
        ga.spectral_embedding(G, 200)


def test_max_iter_of_8_bits():
    """The steps are counted together with it, and may be more than it holds."""
    G = _graph(range(3000), np.roll(range(3000), 1))
    values, _ = ga.spectral_embedding(G, 3, max_iter=100)
    assert ga.spectral_embedding(G, 3, max_iter=np.int8(100))[0].isclose(values)
