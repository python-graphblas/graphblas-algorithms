"""pagerank and its personalized forms as library functions, against a dense linear solve."""

import graphblas as gb
import networkx as nx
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


@pytest.mark.parametrize(
    ("G", "hint"),
    [
        (None, "got NoneType"),
        ([[0, 1], [1, 0]], "got list"),
        (gb.Vector(float, 3), "got Vector"),
        (np.eye(3), r"`ga\.DiGraph\.from_dense`"),
        (nx.path_graph(3), r"`ga\.Graph\.from_networkx`"),
        (nx.MultiDiGraph([(0, 1)]), r"`ga\.DiGraph\.from_networkx`"),
    ],
)
def test_what_is_not_a_graph_is_refused(G, hint):
    text = "Expected a Graph, a DiGraph or a graphblas Matrix; .*"
    with pytest.raises(TypeError, match=text + hint):
        ga.pagerank(G)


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
    with pytest.raises(TypeError, match="a list of nodes, or a Matrix"):
        ga.personalized_pagerank(G, seeds[0, :].new())
    seeds[1, 1] = 0
    with pytest.raises(ZeroDivisionError, match="a row of seeds sums to 0"):
        ga.personalized_pagerank(G, seeds)


@pytest.mark.parametrize("rank", [ga.personalized_pagerank, ga.approximate_personalized_pagerank])
def test_no_seeds(rank):
    assert rank(WEIGHTED, []).shape == (0, 4)
    assert rank(gb.Matrix(float, 0, 0), []).shape == (0, 0)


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


@pytest.mark.parametrize(("dtype", "values"), [(bool, [1, 1, 1]), ("INT8", [100, 100, 56])])
@pytest.mark.parametrize("nodes", [None, [3, 1, 0]])
@pytest.mark.parametrize("name", ["personalization", "dangling"])
def test_google_matrix_takes_weights_of_nodes_of_any_dtype(dtype, values, nodes, name):
    """As INT8, the values add up to 0. Node 3 has no edge, so its row is where `dangling` goes."""
    v = gb.Vector.from_coo([0, 1, 2], values, size=4, dtype=dtype)
    got = ga.google_matrix(WEIGHTED, nodes, **{name: v})
    assert got.reduce_rowwise().new().to_dense() == pytest.approx(np.ones(got.nrows))
    assert got.isclose(ga.google_matrix(WEIGHTED, nodes, **{name: v.dup(float)}))


def test_google_matrix_has_no_entry_for_a_weight_of_0():
    """Nor for -0.0, which can count as true in a mask of SuiteSparse:GraphBLAS 10.5."""
    v = gb.Vector.from_dense([-0.0, 1.0, 2.0, 0.0])
    expected = ga.google_matrix(WEIGHTED, personalization=gb.select.valuene(v, 0).new())
    assert expected.nvals < 16
    assert ga.google_matrix(WEIGHTED, personalization=v).isequal(expected)


@pytest.mark.parametrize("name", ["personalization", "dangling"])
def test_google_matrix_refuses_complex_weights_of_nodes(name):
    with pytest.raises(TypeError, match=f"{name} must be real numbers"):
        ga.google_matrix(WEIGHTED, **{name: gb.Vector.from_scalar(1j, 4)})


def test_values_that_make_no_ranks():
    A = gb.Matrix.from_coo([0, 1], [1, 0], 1.0)
    imaginary = gb.Matrix.from_coo([0, 1], [1, 0], 1j)
    for call in [
        lambda: ga.pagerank(imaginary),
        lambda: ga.pagerank(A, personalization=imaginary[0, :].new()),
        lambda: ga.personalized_pagerank(imaginary, [0]),
        lambda: ga.personalized_pagerank(A, imaginary),
        lambda: ga.approximate_personalized_pagerank(imaginary, [0]),
    ]:
        with pytest.raises(TypeError, match="not complex"):
            call()


@each_graph
@pytest.mark.parametrize("alpha", [0.0, 0.85])
def test_a_push_with_a_tiny_epsilon_is_exact(G, alpha):
    n = len(G)
    ranks = ga.approximate_personalized_pagerank(G, list(range(n)), 1e-14, alpha=alpha).to_dense(
        0.0
    )
    for i in range(n):
        assert ranks[i] == pytest.approx(_exact(G, alpha, p=np.eye(n)[i]), abs=1e-11)


def _random(n, *, weighted):
    """Edges at random, with nodes that have none and some that point nowhere."""
    rng = np.random.default_rng(0)
    rows, cols = rng.integers(0, n - 5, (2, 3 * n))
    vals = rng.random(3 * n) if weighted else np.ones(3 * n)
    return gb.Matrix.from_coo(rows, cols, vals, nrows=n, ncols=n, dup_op=gb.binary.max)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("epsilon", [1e-1, 1e-2, 1e-4])
def test_what_a_push_leaves_out(weighted, directed, epsilon):
    A = _random(60, weighted=weighted)
    G = ga.DiGraph(A) if directed else ga.Graph(_symmetric(A))
    # Many seeds, so that some finish long before others.
    ranks = ga.approximate_personalized_pagerank(G, list(range(60)), epsilon).to_dense(0.0)
    short = np.array([_exact(G, p=p) for p in np.eye(60)]) - ranks
    assert short.min() > -1e-14
    assert short.sum(axis=1) == pytest.approx(1 - ranks.sum(axis=1))
    assert short.max() > epsilon / 100
    if not directed:
        dense = G.matrix.to_dense(0.0)
        sums = dense.sum(axis=1)
        degree = sums / dense[dense > 0].mean()
        assert (short[sums > 0] <= epsilon * degree + 1e-14).all()


def test_what_a_node_keeps_back_is_counted_there():
    ranks = ga.approximate_personalized_pagerank(WEIGHTED, [2, 0], 1e9)
    assert ranks.isclose(gb.Matrix.from_coo([0, 1], [2, 0], 0.15, nrows=2, ncols=4))


def test_seeds_that_finish_early_are_set_aside():
    """All in one call have the ranks that each has alone."""
    A = _random(60, weighted=True)
    together = ga.approximate_personalized_pagerank(A, list(range(60)), 1e-2)
    for i in range(60):
        alone = ga.approximate_personalized_pagerank(A, [i], 1e-2)
        assert together[[i], :].new().isclose(alone)


def test_one_entry_of_a_push_can_be_far_off_in_a_directed_graph():
    """Each of 100 nodes keeps a little back, and all of it was going to the same place."""
    out = [(0, i, 1.0) for i in range(1, 101)] + [(i, 101, 1.0) for i in range(1, 101)]
    G = ga.DiGraph(_matrix([*out, (101, 101, 1.0)], 102))
    ranks = ga.approximate_personalized_pagerank(G, [0], 0.01).to_dense(0.0)[0]
    short = _exact(G, p=np.eye(102)[0]) - ranks
    assert short[101] > 50 * 0.01
    assert short.sum() == pytest.approx(1 - ranks.sum())


def test_a_push_stays_near_its_seed():
    n = 10_000
    ring = gb.Matrix.from_coo(np.arange(n), np.roll(np.arange(n), -1), 1.0)
    ranks = ga.approximate_personalized_pagerank(ga.Graph(_symmetric(ring)), [0, 5000], 1e-4)
    assert ranks.shape == (2, n)
    assert ranks.nvals < 200
    near = ranks.to_dense(0.0)
    assert near[1] == pytest.approx(np.roll(near[0], 5000))


def test_the_scale_of_the_weights_does_not_change_a_push():
    A = _random(60, weighted=True)
    ranks = ga.approximate_personalized_pagerank(A, [0, 1], 1e-2)
    # A power of 2, so that no weight is rounded.
    assert ranks.isclose(ga.approximate_personalized_pagerank((A * 1024).new(), [0, 1], 1e-2))
    ones = gb.unary.one(A).new()
    ranks = ga.approximate_personalized_pagerank(ones, [0, 1], 1e-2)
    assert ranks.isclose(ga.approximate_personalized_pagerank((ones * 7).new(), [0, 1], 1e-2))
    assert ranks.isclose(
        ga.approximate_personalized_pagerank(ga.DiGraph(A, weight=None), [0, 1], 1e-2)
    )


def test_seeds_of_a_push_are_nodes_or_a_matrix_of_weights():
    G = ga.DiGraph(WEIGHTED, id_to_key=["ada", "bo", "cy", "di"])
    by_name = ga.approximate_personalized_pagerank(G, ["cy", "ada"], 1e-3)
    assert by_name.isclose(ga.approximate_personalized_pagerank(WEIGHTED, [2, 0], 1e-3))
    # "di" has no edge: what is there goes back to both seeds of its row.
    seeds = gb.Matrix.from_coo([0, 0, 1], [0, 3, 1], [3, 1, 5], nrows=2, ncols=4)
    ranks = ga.approximate_personalized_pagerank(G, seeds, 1e-14).to_dense(0.0)
    assert ranks[0] == pytest.approx(_exact(G, p=np.array([3.0, 0, 0, 1])))
    assert ranks[1] == pytest.approx(_exact(G, p=np.array([0, 1.0, 0, 0])))


@pytest.mark.parametrize("rank", [ga.personalized_pagerank, ga.approximate_personalized_pagerank])
def test_a_matrix_of_seeds_may_be_transposed_but_not_negative(rank):
    seeds = gb.Matrix.from_coo([0, 0, 1], [2, 0, 1], [3, 1, 5], nrows=2, ncols=4)
    assert rank(WEIGHTED, seeds.T.new().T).isclose(rank(WEIGHTED, seeds))
    seeds[0, 0] = -1
    with pytest.raises(ValueError, match="weights of the seeds must not be negative"):
        rank(WEIGHTED, seeds)


@pytest.mark.parametrize("weight", [1e-310, 1e308, float("inf"), float("nan")])
@pytest.mark.parametrize("rank", [ga.personalized_pagerank, ga.approximate_personalized_pagerank])
def test_seeds_whose_weights_cannot_be_scaled_are_refused(rank, weight):
    seeds = gb.Matrix.from_coo([0, 0, 1], [0, 1, 2], [weight, weight, 1.0], nrows=2, ncols=4)
    with pytest.raises(ValueError, match="must have a finite sum"):
        rank(WEIGHTED, seeds)


@pytest.mark.parametrize("weight", [1e-310, 1e308, float("inf"), float("nan")])
def test_a_push_refuses_weights_it_cannot_divide_by(weight):
    """Two of 1e308 have an infinite sum, and one over 1e-310 is infinite."""
    A = WEIGHTED.dup()
    A[0, :] = weight
    with pytest.raises(ValueError, match="weights and their sum must be finite"):
        ga.approximate_personalized_pagerank(A, [0])


@pytest.mark.parametrize("scale", [2.0**-990, 2.0**990])
def test_a_push_on_very_small_and_very_large_weights(scale):
    ranks = ga.approximate_personalized_pagerank((WEIGHTED * scale).new(), [0, 1], 1e-3)
    assert ranks.isclose(ga.approximate_personalized_pagerank(WEIGHTED, [0, 1], 1e-3))
    with pytest.raises(ValueError, match="too small for weights"):
        ga.approximate_personalized_pagerank((WEIGHTED * 2.0**1020).new(), [0], 1e-9)
    with pytest.raises(ValueError, match="too small for weights"):
        ga.approximate_personalized_pagerank(WEIGHTED, [0], 5e-324)


def test_what_would_keep_a_push_going_forever_is_refused():
    for epsilon in [0, -1e-3, float("nan")]:
        with pytest.raises(ValueError, match="epsilon must be greater than 0"):
            ga.approximate_personalized_pagerank(WEIGHTED, [0], epsilon)
    for alpha in [-0.1, 1, float("nan")]:
        with pytest.raises(ValueError, match="alpha must be at least 0 and less than 1"):
            ga.approximate_personalized_pagerank(WEIGHTED, [0], alpha=alpha)
    with pytest.raises(ValueError, match="weights must not be negative"):
        ga.approximate_personalized_pagerank((WEIGHTED * -1).new(), [0])
