import numpy as np
import pytest
from graphblas import Matrix, binary, select

from graphblas_algorithms.algorithms import _elimination, _linear


def _grid(m, weight):
    """A Matrix for a grid of m by m nodes. Its eigenvalues are below 4 times the weight."""
    i = np.arange(m * m).reshape(m, m)
    rows = np.r_[i[:, :-1].ravel(), i[:-1].ravel()]
    cols = np.r_[i[:, 1:].ravel(), i[1:].ravel()]
    return Matrix.from_coo(np.r_[rows, cols], np.r_[cols, rows], weight, nrows=m * m, ncols=m * m)


def _random(n, density, radius):
    """With negative numbers and a diagonal, and `radius` the largest size of an eigenvalue."""
    rng = np.random.default_rng(1)
    A = rng.uniform(-1, 3, (n, n)) * (rng.random((n, n)) < density)
    A *= radius / np.abs(np.linalg.eigvals(A)).max()
    return Matrix.from_dense(A, missing_value=0)


@pytest.fixture
def tried(monkeypatch):
    """The ways that were tried."""
    monkeypatch.setattr(_linear, "_SMALL", 0)
    names = []
    for name in ["_by_products", "_by_factors"]:
        way = getattr(_linear, name)
        spy = lambda A, way=way, name=name: names.append(name) or way(A)  # noqa: E731
        monkeypatch.setattr(_linear, name, spy)
    return names


@pytest.mark.parametrize("size", [1, 1e-200, 1e200])
@pytest.mark.parametrize(
    ("A", "ways"),
    [
        (_random(60, 0.1, 0.9), 1),
        (_grid(30, 0.2), 1),
        (_grid(30, 0.7), 2),
        (binary.plus(_grid(30, 0.7) | select.triu(_grid(30, 0.8))).new(), 2),
        (_random(300, 0.1, 9), 3),  # the third is a dense matrix
        (Matrix(float, 5, 5), 1),
    ],
)
def test_each_way(A, ways, size, tried, monkeypatch):
    monkeypatch.setattr(_linear, "_MOST_DENSE", 1000 * (ways == 3))
    b = np.random.default_rng(2).normal(size=A.nrows) * size
    x = _linear.solve(A, b)
    assert tried == ["_by_products", "_by_factors"][:ways]
    expected = np.linalg.solve(np.eye(A.nrows) - A.to_dense(0), b)
    assert x == pytest.approx(expected, rel=1e-9, abs=1e-11 * np.abs(expected).max())


def test_no_answer(tried, monkeypatch):
    n = 50
    swap = Matrix.from_coo(np.arange(n), np.arange(n)[::-1], 1.0)  # its eigenvalues are 1 and -1
    b = np.arange(n)
    with pytest.raises(np.linalg.LinAlgError):
        _linear.solve(swap, b)
    monkeypatch.setattr(_linear, "_MOST_DENSE", 10)
    assert _linear.solve(swap, b) is None


@pytest.mark.parametrize("error", [RuntimeError, MemoryError])
def test_a_dense_matrix_if_the_factors_fail(error, tried, monkeypatch):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(_linear, "splu", fail)
    A = _grid(30, 0.7)
    b = np.arange(900.0)
    expected = np.linalg.solve(np.eye(900) - A.to_dense(0), b)
    assert _linear.solve(A, b) == pytest.approx(expected, rel=1e-9)
    monkeypatch.setattr(_linear, "_MOST_DENSE", 0)
    assert _linear.solve(A, b) is None


def test_factors_that_would_take_too_much_are_not_made(tried, monkeypatch):
    monkeypatch.setattr(_linear, "splu", None)
    monkeypatch.setattr(_linear, "_MOST_DENSE", 0)
    for limit in ["_MOST_FILL", "_MOST_WORK"]:
        with monkeypatch.context() as patch:
            patch.setattr(_elimination, limit, 1000)
            assert _linear.solve(_grid(30, 0.7), np.ones(900)) is None


def test_the_order_is_for_the_edges_in_both_directions(tried, monkeypatch):
    find = _elimination.order_that_fits
    seen = []
    monkeypatch.setattr(_elimination, "order_that_fits", lambda S: seen.append(S) or find(S))
    A = select.triu(_grid(30, 5.0)).new()
    A[3, 3] = 5.0  # which is no edge to another
    _linear.solve(A, np.ones(900))
    (S,) = seen
    assert (S.toarray() == (_grid(30, 1).to_dense(0) > 0)).all()
