"""hits, eigenvector_centrality and katz_centrality against the equations they solve."""

import graphblas as gb
import numpy as np
import pytest
from graphblas import Matrix, Vector, unary

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms._iteration import for_products
from graphblas_algorithms.algorithms.exceptions import (
    ConvergenceFailure,
    GraphBlasAlgorithmException,
)

SOLVERS = [ga.hits, ga.eigenvector_centrality, ga.katz_centrality, ga.pagerank]
each_solver = pytest.mark.parametrize("solve", SOLVERS, ids=lambda func: func.__name__)


def dense_graph(seed, n=12):
    rng = np.random.default_rng(seed)
    A = np.where(rng.random((n, n)) < 0.4, rng.integers(1, 5, (n, n)) / 4, 0)
    A[np.arange(n), np.arange(1, n + 1) % n] = 1  # strongly connected
    A[0, 0] = 1  # and aperiodic
    return A


def as_matrix(A):
    return Matrix.from_dense(A, missing_value=0)


def values(result):
    """The values of all nodes, or of the hubs: those are what `hits` compares."""
    return (result.hubs if isinstance(result, tuple) else result).to_dense(0.0)


def largest_eigenvector(A):
    w, V = np.linalg.eig(A)
    return np.abs(V[:, np.argmax(w.real)].real)


@pytest.mark.parametrize("seed", range(5))
def test_the_answers(seed):
    A = dense_graph(seed)
    M = as_matrix(A)
    x = ga.eigenvector_centrality(M, tol=1e-12)
    assert values(x) == pytest.approx(largest_eigenvector(A.T), abs=1e-9)

    hubs, authorities = scores = ga.hits(M, tol=1e-12)
    assert scores.hubs is hubs
    assert scores.authorities is authorities
    for got, B in [(hubs, A @ A.T), (authorities, A.T @ A)]:
        expected = largest_eigenvector(B)
        assert got.to_dense(0.0) == pytest.approx(expected / expected.sum(), abs=1e-9)
    assert max(ga.hits(M, normalized=False).hubs.to_dense(0.0)) == 1

    alpha = 0.5 / np.abs(np.linalg.eigvals(A)).max()
    beta = np.arange(1.0, len(A) + 1)
    expected = np.linalg.solve(np.eye(len(A)) - alpha * A.T, beta)
    got = ga.katz_centrality(M, alpha, Vector.from_dense(beta), tol=1e-13, normalized=False)
    assert values(got) == pytest.approx(expected, rel=1e-10)


def test_katz_centrality_needs_a_beta_for_every_node():
    beta = Vector.from_coo([0, 2], [1.0, 1.0], size=3)
    with pytest.raises(GraphBlasAlgorithmException, match="beta must have a value for every node"):
        ga.katz_centrality(ga.Graph.from_coo([0, 1], [1, 2]), beta=beta)


def steps_needed(solve, G, **kwargs):
    for steps in range(1, 1000):
        try:
            solve(G, max_iter=steps, **kwargs)
        except ConvergenceFailure:
            continue
        return steps
    raise AssertionError("no convergence")


@each_solver
def test_tol_means_the_same_for_a_graph_of_any_size(solve):
    A = dense_graph(1)
    kwargs = {"alpha": 0.1} if solve is ga.katz_centrality else {}
    copies = np.kron(np.eye(30), A)  # 30 graphs side by side
    steps = steps_needed(solve, as_matrix(A), **kwargs)
    assert steps_needed(solve, as_matrix(copies), **kwargs) == steps
    if solve is ga.katz_centrality:
        assert steps_needed(solve, as_matrix(A), beta=1000.0, **kwargs) == steps


@each_solver
def test_tol_is_a_share_of_the_sum(solve):
    M = as_matrix(dense_graph(2))
    kwargs = {"normalized": False} if solve in {ga.hits, ga.katz_centrality} else {}
    before, after = (values(solve(M, max_iter=k, tol=None, **kwargs)) for k in (3, 4))
    share = np.abs(after - before).sum() / np.abs(after).sum()
    assert values(solve(M, max_iter=4, tol=share * 1.001, **kwargs)) == pytest.approx(after)
    with pytest.raises(ConvergenceFailure, match="in 4 iterations") as info:
        solve(M, max_iter=4, tol=share * 0.999, **kwargs)
    assert info.value.change == pytest.approx(share)
    assert values(info.value.result) == pytest.approx(after)


@each_solver
def test_what_goes_in(solve):
    A = as_matrix(dense_graph(3))
    ones = unary.one(A).new()
    # A graph without weights counts every edge as 1, whatever its Matrix holds.
    got = solve(ga.DiGraph(A, weight=None))
    assert values(got) == pytest.approx(values(solve(ones)))
    with pytest.raises(TypeError, match="must be real numbers"):
        solve(A.dup(complex))
    empty = solve(Matrix(float, 0, 0))
    assert values(empty).size == 0


def test_a_graph_without_edges():
    M = Matrix(float, 3, 3)
    hubs, authorities = ga.hits(M)
    assert hubs.nvals == authorities.nvals == 0
    assert values(ga.eigenvector_centrality(M)) == pytest.approx(3**-0.5)
    assert values(ga.katz_centrality(M)) == pytest.approx(3**-0.5)


def test_a_start_with_missing_entries():
    M = Matrix.from_coo([0, 1], [1, 0], 1.0, nrows=3, ncols=3)
    start = Vector.from_coo([0], [2.0], size=3)
    x = ga.eigenvector_centrality(M, nstart=start)
    assert x.nvals == 3
    assert values(x) == pytest.approx([0.5**0.5, 0.5**0.5, 0], abs=1e-5)
    assert start.nvals == 1


@pytest.mark.parametrize("tol", [1e-6, None])
def test_values_that_cancel_out_are_no_answer(tol):
    cycle = Matrix.from_coo([0, 1, 2], [1, 2, 0], -1.0)
    with pytest.raises(ConvergenceFailure) as info:
        ga.eigenvector_centrality(cycle, tol=tol, max_iter=5)
    assert not values(info.value.result).any()
    opposite = Matrix.from_coo([0, 1], [2, 2], [1.0, -1.0], nrows=3, ncols=3)
    with pytest.raises(ConvergenceFailure) as info:
        ga.hits(opposite, tol=tol, max_iter=5)
    assert not values(info.value.result).any()
    # No weight cancels another here, and Katz centrality with a beta of 0 is 0.
    assert values(ga.eigenvector_centrality(unary.abs(cycle).new(), tol=tol)).all()
    assert not values(ga.katz_centrality(cycle, beta=0.0, tol=tol, max_iter=5)).any()


@pytest.mark.parametrize("solve", [ga.hits, ga.eigenvector_centrality])
def test_a_start_of_zeros_is_refused(solve):
    M = as_matrix(dense_graph(0))
    for start in [Vector.from_dense(np.zeros(12)), Vector(float, 12)]:
        with pytest.raises(ga.exceptions.GraphBlasAlgorithmException, match=r"zero|sum to 0"):
            solve(M, nstart=start)


def test_a_start_of_negative_values_gives_a_positive_answer():
    M = as_matrix(dense_graph(0))
    x = ga.eigenvector_centrality(M, nstart=Vector.from_dense(-1.0 - np.arange(12)), tol=1e-12)
    assert values(x) == pytest.approx(values(ga.eigenvector_centrality(M, tol=1e-12)))
    with pytest.raises(ga.exceptions.GraphBlasAlgorithmException, match="values that sum to 0"):
        ga.eigenvector_centrality(M, nstart=Vector.from_coo([0, 1], [1, -1], size=12))


@pytest.mark.parametrize(("tol", "times"), [(1e-6, 2.1), (1e-6, 2.3), (1e-6, 2.6), (None, 3)])
@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("scale", [1, 50])
def test_katz_says_how_small_alpha_must_be(tol, times, normalized, scale):
    """The values grow until they overflow, which looked like zeros, or like the answer."""
    A = scale * (dense_graph(4, n=40) > 0)
    limit = 1 / np.abs(np.linalg.eigvals(A)).max()
    kwargs = {"tol": tol, "normalized": normalized}
    with pytest.raises(ConvergenceFailure, match="alpha may be too large") as info:
        ga.katz_centrality(as_matrix(A), alpha=times * limit, **kwargs)
    assert float(info.value.hint.split()[-1]) == pytest.approx(limit, rel=0.02)
    x = values(ga.katz_centrality(as_matrix(A), alpha=0.9 * limit, **kwargs))
    y = np.linalg.solve(np.eye(40) - 0.9 * limit * A.T, np.ones(40))
    assert x == pytest.approx(y / np.linalg.norm(y) if normalized else y, rel=1e-3)


def test_too_few_steps_for_katz_are_not_the_fault_of_alpha():
    with pytest.raises(ConvergenceFailure) as info:
        ga.katz_centrality(as_matrix(dense_graph(4)), alpha=0.01, max_iter=1)
    assert info.value.hint is None


@each_solver
@pytest.mark.parametrize("tol", [1e-6, None])
@pytest.mark.parametrize("weight", [np.nan, np.inf])
def test_weights_without_an_answer(solve, tol, weight):
    A = as_matrix(dense_graph(5))
    A[0, 1] = weight
    with pytest.raises(ConvergenceFailure, match="must not be NaN or inf"):
        solve(A, tol=tol)


@pytest.mark.parametrize("scale", [1e-200, 1e-160, 1e-9, 1e-3, 1e200])
def test_eigenvector_centrality_whatever_the_unit_of_the_weights(scale):
    """With small weights the first step changed too little to go on."""
    A = dense_graph(6)
    x = values(ga.eigenvector_centrality(as_matrix(A * scale), tol=1e-9))
    assert x == pytest.approx(largest_eigenvector(A.T), abs=1e-6)
    if scale > 1:
        return
    star = np.zeros((101, 101))
    star[0, 1:] = star[1:, 0] = 1
    x = values(ga.eigenvector_centrality(as_matrix(star * scale), tol=1e-9))
    assert x == pytest.approx([0.5**0.5] + [0.005**0.5] * 100, abs=1e-6)


@pytest.mark.parametrize("weight", [1, 0.01])
def test_nodes_without_edges_do_not_slow_eigenvector_centrality(weight):
    """NetworkX takes 100 steps at most, and 22 for this one."""
    G = ga.Graph.from_coo([0] * 10, range(1, 11), [weight] * 10, n=10_000)
    x = values(ga.eigenvector_centrality(G, max_iter=100))
    assert x[:11] == pytest.approx([0.5**0.5] + [0.05**0.5] * 10, abs=1e-4)
    assert x[11:].max() < 1e-6


def test_eigenvector_centrality_of_a_large_star_with_tiny_weights():
    G = ga.Graph.from_coo([0] * 100_000, range(1, 100_001), [1e-6] * 100_000)
    x = values(ga.eigenvector_centrality(G, max_iter=10))
    assert x[0] == pytest.approx(0.5**0.5)
    assert x[1:] == pytest.approx(200_000**-0.5)


@pytest.mark.parametrize("weight", [-0.3, -1e-3])
def test_eigenvector_centrality_does_not_cancel_the_answer(weight):
    """All nodes are alike here, and the eigenvalue of that is negative."""
    G = ga.Graph.from_coo(range(7), [1, 2, 3, 4, 5, 6, 0], [weight] * 7)
    assert values(ga.eigenvector_centrality(G)) == pytest.approx(7**-0.5)


@pytest.mark.parametrize("weight", [1, 0.1, 1e-200])
def test_eigenvector_centrality_without_a_cycle(weight):
    """No eigenvalue but 0, so the values shrink for ever. NetworkX gives up too."""
    path = ga.DiGraph.from_coo(range(20), range(1, 21), [weight] * 20)
    with pytest.raises(ConvergenceFailure):
        ga.eigenvector_centrality(path)


def test_eigenvector_centrality_where_squares_lose_digits():
    """The squares of weights near 1e-160 have fewer digits than other floats."""
    pair = ga.Graph.from_coo([0], [1], [1e-160])
    assert values(ga.eigenvector_centrality(pair)) == pytest.approx(0.5**0.5)


@each_solver
@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
@pytest.mark.parametrize("dtype", ["INT64", "FP32", None], ids=["INT64", "FP32", "no weights"])
def test_no_step_takes_a_slow_kernel(solve, cls, dtype, monkeypatch, capfd):
    """SuiteSparse:GraphBLAS logs "generic" without a kernel for the types, which takes far longer.

    It may do so before the first step, but as often for five steps as for two.
    """
    monkeypatch.setitem(gb.ss.config, "jit_c_control", "off")
    A = as_matrix(dense_graph(3) + dense_graph(3).T)
    A = (4 * A).new(dtype) if dtype else unary.one(A).new(int)
    options = {"alpha": 1e-3} if solve is ga.katz_centrality else {}
    logged = []
    for steps in (2, 5):
        capfd.readouterr()
        monkeypatch.setitem(gb.ss.config, "burble", True)
        solve(cls(A), max_iter=steps, tol=None, **options)
        monkeypatch.setitem(gb.ss.config, "burble", False)
        log = capfd.readouterr().out
        assert "mxv" in log
        logged.append(log.count("generic"))
    assert logged[0] == logged[1]


def test_for_products(monkeypatch):
    """The copy is as sparse as the matrix, and is not made where it would only take time."""
    A = Matrix.from_dense(np.arange(1, 10).reshape(3, 3))
    A.ss.config["sparsity_control"] = "sparse"
    monkeypatch.setitem(gb.ss.config, "jit_c_control", "run")
    B = for_products(A)
    assert B.isequal(A.dup(float), check_dtype=True)
    assert B.ss.format in {"csr", "csc"}
    assert for_products(B) is B
    monkeypatch.setitem(gb.ss.config, "jit_c_control", "on")
    # A build that cannot compile, as from PyPI, does not take that setting
    assert (for_products(A) is A) == (gb.ss.config["jit_c_control"] == "on")
