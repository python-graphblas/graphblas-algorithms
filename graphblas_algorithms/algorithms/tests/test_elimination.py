from math import inf

import numpy as np
import pytest
from scipy.sparse import coo_array, csr_array, diags_array
from scipy.sparse.linalg import splu

from graphblas_algorithms.algorithms import _elimination
from graphblas_algorithms.algorithms._elimination import (
    Factors,
    by_rows,
    dissect,
    start,
    take_out_nodes,
)


def _symmetric(rows, cols, n):
    values = np.random.default_rng(1).uniform(0.5, 1, len(rows))
    A = coo_array((np.r_[values, values], (np.r_[rows, cols], np.r_[cols, rows])), (n, n))
    return csr_array(A)


def _grid(m):
    i = np.arange(m * m).reshape(m, m)
    rows = np.r_[i[:, :-1].ravel(), i[:-1].ravel()]
    return _symmetric(rows, np.r_[i[:, 1:].ravel(), i[1:].ravel()], m * m)


def _tree(n):
    return _symmetric(np.arange(1, n), np.random.default_rng(0).integers(0, np.arange(1, n)), n)


def _random(n, m):
    """With isolated nodes and several components if `m` is small."""
    rows, cols = np.random.default_rng(0).integers(0, n, (2, m))
    return _symmetric(rows[rows != cols], cols[rows != cols], n)


def _hubs(n):
    """Three nodes with an edge to each of the others, which are on a cycle."""
    i = np.arange(3, n)
    hub = np.repeat([0, 1, 2], n - 3)
    return _symmetric(np.r_[i, i, i, i[1:], n - 1], np.r_[hub, i[:-1], 3], n)


def _with_hub(S, share=1.0):
    """One node more, with an edge to this share of the others."""
    n = S.shape[0]
    S = S.tocoo()
    above = S.row < S.col
    ends = np.random.default_rng(2).permutation(n)[: int(share * n)]
    rows, cols = np.r_[S.row[above], ends], np.r_[S.col[above], np.full(len(ends), n)]
    return _symmetric(rows, cols, n + 1)


GRAPHS = {
    "grid": _grid(40),
    "tree": _tree(2000),
    "path": _symmetric(np.arange(999), np.arange(1, 1000), 1000),
    "cycle": _symmetric(np.arange(1000), np.arange(1, 1001) % 1000, 1000),
    "pairs": _symmetric(np.arange(0, 500, 2), np.arange(1, 500, 2), 501),
    "parts": _random(2000, 1500),
    "random": _random(500, 2000),
    "hubs": _hubs(1000),
    "hub and tree": _with_hub(_tree(2000)),
    "hub and grid": _with_hub(_grid(40), 0.5),
    "hub and parts": _with_hub(_random(2000, 1500), 0.3),
    "complete": _symmetric(*np.triu_indices(150, 1), 150),
    "no edges": csr_array((5, 5)),
}


def _check(S, order, fill, work):
    """Compare the bounds with the factors, and return the true work."""
    assert np.array_equal(np.sort(order), np.arange(S.shape[0]))
    H = (diags_array(S.sum(axis=0) + 1) - S)[order][:, order].tocsc()
    options = {"SymmetricMode": True}
    factors = splu(H, permc_spec="NATURAL", diag_pivot_thresh=0, options=options)
    columns = np.diff(factors.L.indptr)
    assert columns.sum() <= fill
    assert columns @ columns <= work
    return columns @ columns


@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("small_part", [5, 100])
def test_the_factors_are_within_the_bounds(name, small_part, monkeypatch):
    monkeypatch.setattr(_elimination, "_SMALL_PART", small_part)
    S = GRAPHS[name]
    first = start(S)
    _check(S, *by_rows(*first))
    order, fill, work = dissect(*first, inf)
    least = _check(S, order, fill, work)
    assert dissect(*first, 10 * work) is not None
    if len(first[2]) > 1:  # but for a tree
        assert dissect(*first, 0.1 * least) is None


def test_the_factors_of_grids_and_trees_are_small():
    n = 100**2
    first = start(_grid(100))
    order, fill, work = dissect(*first, inf)
    assert fill < 3 * n * np.log2(n)
    assert work < 25 * n**1.5
    assert work < 0.4 * by_rows(*first)[2]
    n = 50_000
    order, fill, work = by_rows(*start(_tree(n)))
    assert fill <= 2 * n
    order, fill, work = by_rows(*start(_with_hub(_tree(n), 0.5)))
    assert fill <= 3 * n


def test_what_a_hub_is():
    """Those with many neighbors, and the more of them there are, the more it takes."""
    S = _random(2000, 1500)
    for share in [0.05, 0.3, 0.15, 0.25]:  # 100, 600, 300 and 500, where 4 * 2000**0.5 is 179
        S = _with_hub(S, share)
    assert start(S)[1].tolist() == [2001, 2003]
    for S in [_with_hub(_grid(40), 0.09), _tree(2000), csr_array((0, 0))]:
        assert start(S)[1].size == 0


def test_a_clique_has_few_hubs():
    clique, path = np.triu_indices(300, 1), np.arange(299, 2000)
    S = _symmetric(np.r_[clique[0], path], np.r_[clique[1], path + 1], 2001)
    order, fill, work = by_rows(*start(S))
    assert fill < 1.2 * 300**2 / 2


def test_hubs_that_each_have_a_place():
    """They cost little there, and would cost much if each had an entry in every column."""
    n, num = 20_000, 20  # with 1000 neighbors each, and 4 * n**0.5 is 566
    i = np.arange(n)
    S = _symmetric(np.r_[i[1:], i], np.r_[i[:-1], n + i * num // n], n + num)
    order, fill, work = dissect(*start(S), inf)
    assert fill < 10 * n


def test_the_order_of_many_neighbors(monkeypatch):
    """SciPy takes the square of their number, unless they are sorted by degree."""
    find, seen = _elimination.reverse_cuthill_mckee, []
    monkeypatch.setattr(
        _elimination, "reverse_cuthill_mckee", lambda T, **kw: seen.append(T) or find(T, **kw)
    )
    monkeypatch.setattr(_elimination, "_MANY", 100)
    S = _with_hub(_grid(150), 0.02)  # it has 450 neighbors, and they would have to be 600
    order, fill, work = by_rows(*start(S))
    assert np.array_equal(np.sort(order), np.arange(S.shape[0]))
    monkeypatch.setattr(_elimination, "_MANY", inf)
    assert fill == pytest.approx(by_rows(*start(S))[1], rel=0.1)  # the order is as good
    T, _unsorted = seen
    degree = np.diff(T.indptr)
    assert degree[-1] == 450
    assert (np.diff(degree) >= 0).all()
    assert (np.diff(T.indices[T.indptr[-2] :]) > 0).all()


@pytest.mark.parametrize("name", GRAPHS)
def test_solutions(name):
    S = GRAPHS[name]
    diagonal = S.sum(axis=0) + 0.1
    b = np.random.default_rng(0).normal(size=(S.shape[0], 3))
    factors = Factors(S, diagonal)
    assert factors.make()
    for rhs in [b, b[:, 0]]:
        assert (diags_array(diagonal) - S) @ factors.solve(rhs) == pytest.approx(rhs, abs=1e-10)


def test_what_takes_less(monkeypatch):
    calls = []
    for f in [by_rows, dissect]:
        name = f.__name__
        spy = lambda *args, f=f, name=name: calls.append(name) or f(*args)  # noqa: E731
        monkeypatch.setattr(_elimination, name, spy)
    S = _grid(100)
    factors = Factors(S, S.sum(axis=0) + 1)
    assert not factors.take_less(1e6, 1)
    assert calls == []  # not even a look is worth it
    assert not factors.take_less(7e7, 1)
    assert calls == ["by_rows"]
    assert factors.take_less(1e9, 1)
    assert not factors.take_less(1e9, 1000)
    assert factors.take_less(7e7, 1)  # with the better order
    assert calls == ["by_rows", "dissect"]
    assert not factors.take_less(1e7, 1)
    assert factors.make()
    assert factors.take_less(1e7, 1)  # as they are made now
    calls.clear()
    path = GRAPHS["path"]
    assert Factors(path, path.sum(axis=0) + 1).take_less(1e7, 1)
    S = _random(20_000, 80_000)  # far too much for so many nodes
    assert not Factors(S, S.sum(axis=0) + 1).take_less(inf, 1)
    assert calls == ["by_rows", "by_rows"]


def test_a_search_in_vain_is_not_repeated(monkeypatch):
    calls = []
    monkeypatch.setattr(_elimination, "dissect", lambda *args: calls.append(args[-1]))
    S = _grid(100)
    factors = Factors(S, S.sum(axis=0) + 1)
    for time in [9.8e7, 9.9e7, 1e8]:
        assert not factors.take_less(time, 0)
    assert len(calls) == 1


@pytest.mark.parametrize("name", ["_MOST_FILL", "_MOST_WORK"])
def test_too_much_memory_or_time(name, monkeypatch):
    S = GRAPHS["grid"]
    assert Factors(S, S.sum(axis=0) + 1).take_less(inf, 1)
    monkeypatch.setattr(_elimination, name, 1000)
    assert not Factors(S, S.sum(axis=0) + 1).take_less(inf, 1)


@pytest.mark.parametrize("n", [0, 1, 2, 64, 65, 66, 200])
def test_nodes_taken_out_in_blocks(n):
    """As one by one."""
    rng = np.random.default_rng(n)
    W = 10 ** rng.uniform(-20, 20, (n, n)) * (rng.random((n, n)) < 0.1) + np.eye(n, k=-1)
    A = W.copy()
    expected = np.ones(n)
    for k in range(n - 1, 0, -1):
        expected[k] = A[k, :k].sum()
        A[:k, :k] += np.outer(A[:k, k], A[k, :k] / expected[k])
    sums = take_out_nodes(W)
    np.testing.assert_allclose(sums, expected, rtol=1e-12)
    np.testing.assert_allclose(np.triu(W, 1), np.triu(A, 1), rtol=1e-12)


def test_nodes_that_do_not_lead_to_the_first():
    W = np.diag(np.ones(99), k=-1)
    assert (take_out_nodes(W.copy()) == 1).all()
    W[70, 69] = 0
    assert (take_out_nodes(W) == [1] + [0] * 70 + [1] * 29).all()
