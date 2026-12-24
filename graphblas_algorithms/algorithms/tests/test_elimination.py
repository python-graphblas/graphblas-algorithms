from math import inf

import numpy as np
import pytest
from scipy.sparse import coo_array, csr_array, diags_array
from scipy.sparse.linalg import splu

from graphblas_algorithms.algorithms import _elimination
from graphblas_algorithms.algorithms._elimination import Factors, by_rows, dissect, start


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


GRAPHS = {
    "grid": _grid(40),
    "tree": _tree(2000),
    "path": _symmetric(np.arange(999), np.arange(1, 1000), 1000),
    "cycle": _symmetric(np.arange(1000), np.arange(1, 1001) % 1000, 1000),
    "pairs": _symmetric(np.arange(0, 500, 2), np.arange(1, 500, 2), 501),
    "parts": _random(2000, 1500),
    "random": _random(500, 2000),
    "hubs": _hubs(1000),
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
    if len(first[1]) > 0:  # but for a tree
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
