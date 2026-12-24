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
        (_grid(30, -5.0), 2),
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


def _path(n):
    i = np.arange(n - 1)
    return Matrix.from_coo(np.r_[i, i + 1], np.r_[i + 1, i], 1.0, nrows=n, ncols=n)


@pytest.mark.parametrize("way", ["_by_products", "_by_factors"])
@pytest.mark.parametrize("weight", [1e6, 1e12, 1e20])
@pytest.mark.filterwarnings("error")
def test_a_heavy_edge_elsewhere(weight, way, monkeypatch):
    """The large number at node 0 says nothing of how exact the others must be."""
    monkeypatch.setattr(_linear, "_SMALL", 0)
    monkeypatch.setattr(_linear, "_MOST_DENSE", 0)
    for name in {"_by_products", "_by_factors"} - {way}:
        monkeypatch.setattr(_linear, name, lambda A: None)
    A = _path(600).apply(binary.times, right=0.4).new()
    A[1, 0] = 0  # no walk goes from node 0 to the others
    expected = np.linalg.solve(np.eye(600) - A.to_dense(0), np.ones(600))
    A[0, 300] = weight
    x = _linear.solve(A, np.ones(600))
    if weight > 1e6 and way == "_by_products" and x is None:
        return  # and the factors have a turn
    assert x[1:] == pytest.approx(expected[1:], rel=1e-9)


def test_each_node_is_checked_by_its_own_terms():
    A = _path(100).apply(binary.times, right=0.4).new()
    A[1, 0] = 0
    A[0, 50] = 1e12
    b = np.ones(100)
    expected = np.linalg.solve(np.eye(100) - A.to_dense(0), b)

    def approximate(b):  # right for node 0, and else to 6 digits
        x = np.linalg.solve(np.eye(100) - A.to_dense(0), b)
        x[1:] *= 1 + 1e-6
        x[0] = b[0] + _linear.multiply(A, x)[0]
        return x

    x = _linear._refined(approximate, A, b)
    assert x[1:] == pytest.approx(expected[1:], rel=1e-11)


def test_a_heavy_edge_from_a_node_with_0(monkeypatch):
    """It adds nothing, and must not hide that the others are wrong."""
    monkeypatch.setattr(_linear, "_SMALL", 0)
    A = _path(601).apply(binary.times, right=1 + 1e-12).new()
    A[599, 600] = A[600, 599] = 0
    b = np.ones(601)
    b[600] = 0
    expected = np.linalg.solve(np.eye(601) - A.to_dense(0), b)
    for weight in [1e12, 1e20]:
        A[300, 600] = weight
        assert _linear.solve(A, b) == pytest.approx(expected, rel=1e-6)


def test_a_sum_of_many(tried):
    """It is not as exact as others, and that is no reason to give up."""
    n = 200_000
    i = np.arange(1, n)
    A = Matrix.from_coo(np.r_[0 * i, i], np.r_[i, 0 * i], 0.9 / (n - 1) ** 0.5, nrows=n, ncols=n)
    x = _linear.solve(A, np.ones(n))
    assert tried == ["_by_products"]
    a = 0.9 / (n - 1) ** 0.5
    hub = (1 + a * (n - 1)) / (1 - 0.81)
    assert x[0] == pytest.approx(hub, rel=1e-9)
    assert x[1:] == pytest.approx(1 + a * hub, rel=1e-9)


def test_from_one_node(tried):
    """Without a guess to start from, SciPy gives up if no walk leads back to the node."""
    rng = np.random.default_rng(0)
    A = np.tril(rng.random((400, 400)) < 0.02, -1) * 0.3
    b = np.zeros(400)
    b[3] = 1e-3
    x = _linear.solve(Matrix.from_dense(A, missing_value=0), b)
    assert tried == ["_by_products"]
    assert x == pytest.approx(np.linalg.solve(np.eye(400) - A, b), rel=1e-9, abs=1e-20)


@pytest.mark.filterwarnings("error")
def test_numbers_out_of_range(tried, monkeypatch):
    monkeypatch.setattr(_linear, "_MOST_DENSE", 0)
    i = np.arange(999)
    A = Matrix.from_coo(i + 1, i, 3.0, nrows=1000, ncols=1000)  # up to 3 to the power of 999
    assert _linear.solve(A, np.ones(1000)) is None
    assert tried == ["_by_products", "_by_factors"]


@pytest.mark.filterwarnings("error")
def test_nothing_to_add(tried):
    assert not _linear.solve(_grid(30, 0.2), np.zeros(900)).any()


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
