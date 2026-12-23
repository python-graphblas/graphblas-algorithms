"""spectral_embedding against all eigenvalues of the dense matrix, and its check of itself."""

import numpy as np
import pytest
from graphblas import Matrix, binary

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import _spectral
from graphblas_algorithms.algorithms.exceptions import ConvergenceFailure, NoPath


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


@pytest.fixture
def iterate(monkeypatch):
    """Do not take the shortcut for small graphs."""
    monkeypatch.setattr(_spectral, "SMALL", 0)


def _check(G, k, values, vectors):
    d, L = _dense(G)
    values, Y = values.to_dense(), vectors.to_dense()
    assert Y.shape == (len(G), k)
    assert values == pytest.approx(np.linalg.eigvalsh(L)[1 : k + 1], rel=1e-6, abs=1e-13)
    assert d @ Y / d.sum() == pytest.approx(np.zeros(k), abs=1e-9)
    assert Y.T @ (d[:, None] * Y) / d.sum() == pytest.approx(np.eye(k), abs=1e-9)
    X = Y * np.sqrt(d / d.sum())[:, None]
    assert (np.linalg.norm(L @ X - X * values, axis=0) <= 1.01e-4 * values + 1e-13).all()


@pytest.mark.parametrize("k", [1, 2, 7])
@pytest.mark.parametrize("name", GRAPHS)
def test_small_graphs(name, k):
    _check(GRAPHS[name], k, *ga.spectral_embedding(GRAPHS[name], k, weighted=True))


@pytest.mark.parametrize("k", [1, 2, 7])
@pytest.mark.parametrize("name", GRAPHS)
def test_iterations(iterate, name, k):
    _check(GRAPHS[name], k, *ga.spectral_embedding(GRAPHS[name], k, weighted=True, seed=k))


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
def test_finds_what_it_missed(iterate, monkeypatch, name, check):
    """The first vector is kept from the iterations until the check sees that it is missing."""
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
    values, vectors = ga.spectral_embedding(G, k, weighted=True, seed=0)
    if check:
        assert len(checks) > 1
        _check(G, k, values, vectors)
    else:  # the check is what makes it right
        true = np.linalg.eigvalsh(_dense(G)[1])[1 : k + 1]
        assert values.to_dense() != pytest.approx(true, rel=1e-3)


def test_a_part_that_hangs_by_a_thread(iterate):
    size = 40
    G = _two_groups(size)
    A = G.matrix.dup()
    A[0, size] = A[size, 0] = 1e-20
    values, vectors = ga.spectral_embedding(ga.Graph(A), 1, weighted=True, seed=0)
    assert 0 <= values[0].value < 1e-14
    side = np.sign(vectors.to_dense()[:, 0])
    assert side.tolist() == [side[0]] * size + [-side[0]] * size


def test_weights_count_only_if_asked_and_in_proportion():
    G = GRAPHS["weighted"]
    plain = ga.spectral_embedding(G, 2)[0]
    ones = ga.Graph(G.matrix.apply(binary.pair, 1).new())
    assert plain.isclose(ga.spectral_embedding(ones, 2, weighted=True)[0])
    values = ga.spectral_embedding(G, 2, weighted=True)[0]
    assert not plain.isclose(values, rel_tol=0.01)
    huge = ga.Graph((G.matrix * 1e305).new())  # a sum of these is infinite
    assert values.isclose(ga.spectral_embedding(huge, 2, weighted=True)[0], rel_tol=1e-9)


def test_says_when_it_did_not_get_there():
    n = 5000
    G = _graph(np.arange(n - 1), np.arange(1, n))
    with pytest.raises(ConvergenceFailure, match=r"in 500 iterations.* raise max_iter") as info:
        ga.spectral_embedding(G, 2, max_iter=500, seed=0)
    values, vectors = info.value.result
    assert values.size == 2
    assert vectors.shape == (n, 2)


def test_many_equal_values_take_fewer_products_with_a_larger_k():
    G = _star_of_paths(20, 100)  # with 19 of them
    with pytest.raises(ConvergenceFailure, match="a larger k takes fewer"):
        ga.spectral_embedding(G, 1, max_iter=2000, seed=0)
    values, _ = ga.spectral_embedding(G, 19, max_iter=2000, seed=0)
    assert values.to_dense() == pytest.approx(np.full(19, values[0].value))


@pytest.mark.parametrize("small", [1e-6, 1e-10, 1e-12])
def test_parts_that_are_all_but_separate(iterate, small):
    """The value is right to about 1e-14, however small it is."""
    u, v = np.triu_indices(40, 1)
    G = _graph(np.r_[u, u + 40, 0], np.r_[v, v + 40, 40], np.r_[np.ones(2 * len(u)), small])
    values, vectors = ga.spectral_embedding(G, 1, weighted=True, seed=0)
    assert values[0].value == pytest.approx(2 * small / (39 * 40), abs=2e-14)
    x = vectors.to_dense()[:, 0]
    assert x * np.sign(x[0]) == pytest.approx(np.repeat([1, -1], 40), abs=1e-3)


def test_not_connected():
    edges = [0, 1, 2], [1, 2, 3]
    G = _graph(*edges, [1, 0, 1])
    assert ga.spectral_embedding(G, 1)[0].size == 1
    with pytest.raises(NoPath, match="weight 0 counts as none"):
        ga.spectral_embedding(G, 1, weighted=True)
    with pytest.raises(NoPath, match="not connected"):
        ga.spectral_embedding(ga.Graph(Matrix(bool, 3, 3)), 1)


def test_a_weight_too_small_beside_the_others():
    """It is 0 as a share of the greatest."""
    with pytest.raises(NoPath, match="weight 0 counts as none"):
        ga.spectral_embedding(
            _graph([0, 1, 2], [1, 2, 3], [1e300, 1e-300, 1e300]), 1, weighted=True
        )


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
        ga.spectral_embedding(G, 1, weighted=True)
    assert ga.spectral_embedding(G, 1)[0].size == 1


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
