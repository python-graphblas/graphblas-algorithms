"""pagerank and personalized_pagerank as library functions, against a dense linear solve."""

import subprocess
import sys

import graphblas as gb
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.exceptions import ConvergenceFailure


def _matrix(edges, n):
    rows, cols, vals = zip(*edges, strict=True) if edges else ((), (), ())
    return gb.Matrix.from_coo(rows, cols, vals, nrows=n, ncols=n, dtype=float)


def _symmetric(A):
    return gb.binary.max(A | A.T).new()


CYCLE = _matrix([(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0), (0, 2, 1.0)], 3)
WEIGHTED = _matrix([(0, 1, 2.0), (0, 2, 0.5), (1, 2, 1.0), (2, 0, 3.0), (2, 2, 1.0)], 4)
GRAPHS = {
    "directed": ga.DiGraph(CYCLE),
    "dangling, self-loop, isolated": ga.DiGraph(WEIGHTED),
    "one weight": ga.DiGraph((CYCLE * 7.0).new()),
    "zero weights": ga.DiGraph(_matrix([(0, 1, 0.0), (1, 2, 1.0), (2, 0, 2.0)], 3)),
    "all weights zero": ga.DiGraph(_matrix([(0, 1, 0.0), (1, 2, 0.0)], 3)),
    "undirected": ga.Graph(_symmetric(WEIGHTED)),
    "no edges": ga.DiGraph(_matrix([], 3)),
    "one node": ga.Graph(_matrix([], 1)),
}
each_graph = pytest.mark.parametrize("G", GRAPHS.values(), ids=GRAPHS)


def _exact(G, alpha=0.85, p=None, d=None):
    """Solve `x = alpha * (S.T @ x) + (1 - alpha) * p`, where a dangling row of S is d."""
    A = G.matrix.to_dense(0.0)
    n = len(A)
    p = np.full(n, 1 / n) if p is None else p / p.sum()
    d = p if d is None else d / d.sum()
    sums = A.sum(axis=1)
    S = np.array([row / total if total else d for row, total in zip(A, sums, strict=True)])
    return np.linalg.solve(np.eye(n) - alpha * S.T, (1 - alpha) * p)


def _weights(n, start):
    """Weights with a missing entry, unless there is only one node."""
    weights = np.arange(start, start + n, dtype=float)
    if n > 1:
        weights[1] = 0.0
    return weights, gb.select.valuene(gb.Vector.from_dense(weights), 0).new()


@each_graph
@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.85])
@pytest.mark.parametrize("personalized", [False, True])
@pytest.mark.parametrize("dangling", [False, True])
def test_pagerank_is_the_solution_of_its_equation(G, alpha, personalized, dangling):
    p, p_vector = _weights(len(G), 1) if personalized else (None, None)
    d, d_vector = _weights(len(G), 3) if dangling else (None, None)
    ranks = ga.pagerank(G, alpha, p_vector, dangling=d_vector, tol=1e-12, max_iter=500)
    assert ranks.nvals == len(G)
    assert ranks.to_dense() == pytest.approx(_exact(G, alpha, p, d), abs=1e-11)


def test_a_matrix_is_a_directed_graph_and_is_left_alone():
    A = WEIGHTED.dup()
    assert ga.pagerank(A).isclose(ga.pagerank(ga.DiGraph(A)))
    assert ga.personalized_pagerank(A, [0]).isclose(ga.personalized_pagerank(ga.DiGraph(A), [0]))
    assert A.isequal(WEIGHTED)
    assert ga.pagerank(A.T).isclose(ga.pagerank(A.T.new()))


def test_the_values_are_read_only_as_weights():
    ones = ga.pagerank(gb.unary.one(WEIGHTED).new())
    assert ga.pagerank(ga.DiGraph(WEIGHTED, weight=None)).isclose(ones)
    assert not ga.pagerank(ga.DiGraph(WEIGHTED, weight="cost")).isclose(ones)
    assert ga.pagerank(ga.DiGraph(WEIGHTED.dup(bool), weight=None)).isclose(ones)
    # Bools say which edges exist, unless they are named as weights.
    bools = (WEIGHTED > 1).new()
    assert ga.pagerank(bools).isclose(ones)
    weighted = ga.DiGraph(bools, weight="weight")
    assert ga.pagerank(weighted).isclose(ga.pagerank(bools.dup(int)))


@pytest.mark.parametrize("G", [None, [[0, 1], [1, 0]], gb.Vector(float, 3)])
def test_what_is_not_a_graph_is_refused(G):
    with pytest.raises(TypeError, match="Expected a Graph, a DiGraph or a graphblas Matrix"):
        ga.pagerank(G)


def test_no_nodes():
    assert ga.pagerank(gb.Matrix(float, 0, 0)).size == 0


def _steps(G, tol, **kwargs):
    for max_iter in range(200):
        try:
            ga.pagerank(G, tol=tol, max_iter=max_iter, **kwargs)
        except ConvergenceFailure:
            continue
        return max_iter
    raise AssertionError


def test_tol_means_the_same_on_a_graph_of_any_size():
    """Many copies of a graph have its ranks, shared out, so they need as many steps."""
    copies = ga.DiGraph(gb.Vector.from_dense(np.ones(50)).diag().kronecker(WEIGHTED).new())
    assert _steps(copies, 1e-6) == _steps(ga.DiGraph(WEIGHTED), 1e-6) > 5


@each_graph
@pytest.mark.parametrize("tol", [1e-2, 1e-6])
def test_tol_bounds_the_error(G, tol):
    error = np.abs(ga.pagerank(G, tol=tol).to_dense() - _exact(G)).sum()
    assert error <= tol * 0.85 / 0.15 + 1e-14


def test_the_defaults_are_enough_for_the_slowest_graph():
    """Round a long cycle no two changes ever meet, so step k makes 2 * alpha**(k - 1) of them."""
    n = 200
    G = ga.DiGraph(gb.Matrix.from_coo(np.arange(n), np.roll(np.arange(n), -1), 1.0))
    kwargs = {
        "personalization": gb.Vector.from_coo([0], [1.0], size=n),
        "nstart": gb.Vector.from_coo([100], [1.0], size=n),
    }
    ga.pagerank(G, max_iter=91, **kwargs)
    with pytest.raises(ConvergenceFailure, match="did not converge in 90 iterations") as info:
        ga.pagerank(G, max_iter=90, **kwargs)
    assert info.value.change == pytest.approx(2 * 0.85**89)


def test_a_failure_carries_the_last_ranks_and_no_tol_returns_them():
    G = GRAPHS["directed"]
    with pytest.raises(ConvergenceFailure) as info:
        ga.pagerank(G, tol=0.0, max_iter=7)
    assert info.value.iterations == 7
    assert info.value.change > 0
    assert info.value.result.isequal(ga.pagerank(G, tol=None, max_iter=7))
    with pytest.raises(ConvergenceFailure) as info:
        ga.personalized_pagerank(G, [0, 1], tol=0.0, max_iter=7)
    assert info.value.result.isequal(ga.personalized_pagerank(G, [0, 1], tol=None, max_iter=7))


def test_pagerank_resumes_from_nstart():
    G = GRAPHS["dangling, self-loop, isolated"]
    ranks = ga.pagerank(G, tol=1e-12)
    assert ga.pagerank(G, nstart=ranks, max_iter=1).isclose(ranks)


@pytest.mark.parametrize("argument", ["personalization", "dangling", "nstart"])
def test_weights_that_sum_to_zero_are_refused(argument):
    zeros = gb.Vector.from_dense(np.zeros(3))
    with pytest.raises(ZeroDivisionError, match=f"{argument} sums to 0"):
        ga.pagerank(GRAPHS["directed"], **{argument: zeros})


@each_graph
def test_each_row_is_the_pagerank_of_its_seed(G):
    n = len(G)
    ranks = ga.personalized_pagerank(G, list(range(n)), tol=1e-12, max_iter=500)
    assert ranks.shape == (n, n)
    assert ranks.nvals == n * n
    for i in range(n):
        assert ranks[i, :].new().to_dense() == pytest.approx(_exact(G, p=np.eye(n)[i]), abs=1e-11)


def test_seeds_are_nodes_or_a_matrix_of_weights():
    G = ga.DiGraph(WEIGHTED, id_to_key=["ada", "bo", "cy", "di"])
    by_name = ga.personalized_pagerank(G, ["cy", "ada"])
    assert by_name.isclose(ga.personalized_pagerank(WEIGHTED, [2, 0]))
    seeds = gb.Matrix.from_coo([0, 0, 1], [2, 0, 1], [3, 1, 5], nrows=2, ncols=4)
    ranks = ga.personalized_pagerank(G, seeds, tol=1e-12)
    assert ranks[0, :].new().to_dense() == pytest.approx(_exact(G, p=np.array([1.0, 0, 3, 0])))
    assert ranks[1, :].new().to_dense() == pytest.approx(_exact(G, p=np.array([0, 1.0, 0, 0])))
    with pytest.raises(KeyError, match="eve"):
        ga.personalized_pagerank(G, ["eve"])
    with pytest.raises(TypeError, match="a list of nodes or a Matrix"):
        ga.personalized_pagerank(G, seeds[0, :].new())
    seeds[1, 1] = 0
    with pytest.raises(ZeroDivisionError, match="a row of seeds sums to 0"):
        ga.personalized_pagerank(G, seeds)


def test_no_seeds():
    assert ga.personalized_pagerank(WEIGHTED, []).shape == (0, 4)
    assert ga.personalized_pagerank(gb.Matrix(float, 0, 0), []).shape == (0, 0)


@pytest.mark.parametrize("dtype", [bool, "INT8"])
def test_weights_of_nodes_may_be_of_any_dtype(dtype):
    """Bools, such as `labels == 3` gives, have no sum of their own, and an INT8 one wraps."""
    value = 1 if dtype is bool else 100
    v = gb.Vector.from_coo([0, 1, 2], [value] * 3, size=4, dtype=dtype)
    expected = _exact(ga.DiGraph(WEIGHTED), p=np.array([1.0, 1, 1, 0]))
    ranks = ga.pagerank(WEIGHTED, personalization=v, nstart=v, dangling=v, tol=1e-12)
    assert ranks.to_dense() == pytest.approx(expected)
    seeds = gb.Matrix.from_coo([0, 0, 0], [0, 1, 2], [value] * 3, nrows=1, ncols=4, dtype=dtype)
    ranks = ga.personalized_pagerank(WEIGHTED, seeds, tol=1e-12)
    assert ranks[0, :].new().to_dense() == pytest.approx(expected)


def test_networkx_is_not_imported():
    code = (
        "import sys, graphblas as gb, graphblas_algorithms as ga\n"
        "ga.pagerank(gb.Matrix.from_coo([0, 1], [1, 0], 1.0))\n"
        "assert 'networkx' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603


def test_seeds_as_a_transposed_matrix():
    A = gb.Matrix.from_coo([0, 1, 2], [1, 2, 0], 1.0)
    seeds = gb.Matrix.from_coo([0, 2], [0, 1], 1.0, nrows=3, ncols=2)
    assert ga.personalized_pagerank(A, seeds.T).isclose(ga.personalized_pagerank(A, [0, 2]))


def test_values_that_make_no_ranks():
    A = gb.Matrix.from_coo([0, 1], [1, 0], 1.0)
    imaginary = gb.Matrix.from_coo([0, 1], [1, 0], 1j)
    for call in [
        lambda: ga.pagerank(imaginary),
        lambda: ga.pagerank(A, personalization=imaginary[0, :].new()),
        lambda: ga.personalized_pagerank(imaginary, [0]),
        lambda: ga.personalized_pagerank(A, imaginary),
    ]:
        with pytest.raises(TypeError, match="not complex"):
            call()
    with pytest.raises(ValueError, match="negative"):
        ga.personalized_pagerank(A, gb.Matrix.from_coo([0, 0], [0, 1], [3, -1]))
