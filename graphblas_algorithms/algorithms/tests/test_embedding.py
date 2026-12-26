"""fast_random_projection, against the same steps in numpy and on graphs with known groups."""

import graphblas as gb
import numpy as np
import pytest

import graphblas_algorithms as ga


def _random(n, *, weighted=False, seed=0):
    """Edges at random. The last nodes have none, and some others only point or are pointed to."""
    rng = np.random.default_rng(seed)
    rows, cols = rng.integers(0, n - 3, (2, 2 * n))
    vals = rng.random(2 * n) if weighted else np.ones(2 * n)
    return gb.Matrix.from_coo(rows, cols, vals, nrows=n, ncols=n, dup_op=gb.binary.max)


def _symmetric(A):
    return gb.binary.max(A | A.T).new()


def _expected(A, dim, step_weights, seed):
    A = A.to_dense(0.0)
    sums = A.sum(axis=1)
    shares = A / np.where(sums > 0, sums, 1)[:, None]
    X = 2.0 * np.random.default_rng(seed).integers(0, 2, (len(A), dim), dtype=np.int8) - 1
    total = np.zeros_like(X)
    for weight in step_weights:
        # The most that a row can be, and 0 if every walk has ended by this step
        most = shares @ np.linalg.norm(X, axis=1)
        X = shares @ X
        X -= (sums / sums.sum()) @ X
        X[np.linalg.norm(X, axis=1) <= 1e-5 * most] = 0
        X[most == 0] = 0
        total += weight * _unit(X)
    total[np.linalg.norm(total, axis=1) <= 1e-5 * np.abs(step_weights).sum()] = 0
    return _unit(total)


def _unit(X):
    lengths = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(lengths > 0, lengths, 1)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("step_weights", [(1,), (1, 1, 1), (0, 2, 0.5, 1)])
def test_the_steps(weighted, directed, step_weights):
    A = _random(50, weighted=weighted)
    G = ga.DiGraph(A) if directed else ga.Graph(_symmetric(A))
    vectors = ga.fast_random_projection(G, 16, step_weights, seed=3)
    assert vectors.dtype == "FP32"
    assert vectors.nvals == 50 * 16
    expected = _expected(G.matrix, 16, step_weights, 3)
    assert vectors.to_dense() == pytest.approx(expected, abs=1e-5)


def test_many_steps_do_not_lose_the_differences_between_nodes():
    A = _symmetric(_random(200))
    steps = (0,) * 25 + (1,)
    vectors = ga.fast_random_projection(ga.Graph(A), 8, steps, seed=0).to_dense()
    # The signs differ by less than a float32 can hold beside 1 by now.
    assert np.abs(vectors - _expected(A, 8, steps, 0)).max() < 1e-2


def test_nodes_of_one_group_are_alike():
    rng = np.random.default_rng(1)
    group = np.arange(1000) // 100
    rows = np.repeat(np.arange(1000), 6)
    cols = group[rows] * 100 + rng.integers(0, 100, rows.size)
    cols[::6] = rng.integers(0, 1000, 1000)  # one edge in six leaves the group
    A = _symmetric(gb.Matrix.from_coo(rows, cols, 1.0, nrows=1000, ncols=1000))
    vectors = ga.fast_random_projection(ga.Graph(A), seed=0).to_dense()
    alike = vectors @ vectors.T
    np.fill_diagonal(alike, -1)
    assert (group[alike.argmax(axis=1)] == group).mean() > 0.99
    same = group[:, None] == group
    assert alike[same].mean() > 0.3
    assert abs(alike[~same].mean()) < 0.1


def test_a_walk_that_ends_counts_for_nothing_after_that():
    # From 0 and 3 there is one step, to 1. The edges of weight 0 lead nowhere.
    edges = [(0, 1, 1.0), (3, 1, 1.0), (0, 2, 0.0), (2, 4, 1.0), (4, 5, 2.0), (5, 2, 1.0)]
    A = gb.Matrix.from_coo(*zip(*edges, strict=True), nrows=6, ncols=6)
    vectors = ga.fast_random_projection(A, 8, (0, 1), seed=0).to_dense()
    assert not vectors[[0, 1, 3]].any()
    assert np.linalg.norm(vectors[[2, 4, 5]], axis=1) == pytest.approx(1)


def test_the_seed_decides():
    A = _random(50)
    vectors = ga.fast_random_projection(A, 8, seed=0)
    assert vectors.isequal(ga.fast_random_projection(ga.DiGraph(A), 8, seed=0))
    assert not vectors.isequal(ga.fast_random_projection(A, 8, seed=1))
    assert vectors.isequal(ga.fast_random_projection(A, 8, seed=np.random.default_rng(0)))


def test_only_the_ratios_of_the_weights_matter():
    A = _random(50, weighted=True)
    vectors = ga.fast_random_projection(A, 8, seed=0).to_dense()
    larger = ga.fast_random_projection((A * 1024).new(), 8, seed=0)
    assert larger.to_dense() == pytest.approx(vectors, abs=1e-5)
    ones = gb.unary.one(A).new()
    vectors = ga.fast_random_projection(ones, 8, seed=0).to_dense()
    for same in [(ones * 7).new(), ones.dup("INT8"), ones.dup(bool), ga.DiGraph(A, weight=None)]:
        result = ga.fast_random_projection(same, 8, seed=0)
        assert result.to_dense() == pytest.approx(vectors, abs=1e-5)


def test_nodes_with_nothing_to_go_by():
    A = gb.Matrix.from_coo([0, 1, 2], [1, 2, 0], 1.0, nrows=5, ncols=5)
    vectors = ga.fast_random_projection(A, 4, seed=0).to_dense()
    assert (vectors[3:] == 0).all()
    for G in [gb.Matrix(float, 3, 3), gb.Matrix.from_coo([0], [1], 0.0, nrows=3, ncols=3)]:
        assert ga.fast_random_projection(G, 4).isequal(gb.Matrix.from_scalar(0, 3, 4, dtype="FP32"))
    assert ga.fast_random_projection(gb.Matrix(float, 0, 0), 4).shape == (0, 4)


LOOPED = gb.Matrix.from_scalar(1.0, 5, 5)  # every node points to every node
STAR = _symmetric(gb.Matrix.from_coo([0] * 6, range(1, 7), 1.0, nrows=7, ncols=7))


@pytest.mark.parametrize("steps", [(1,), (0, 1), (1, 1, 1)])
def test_a_node_like_the_average_gets_zeros(steps):
    """What is left of its vector is rounding, and scaling it up would make a feature of it."""
    assert not ga.fast_random_projection(LOOPED, 8, steps, seed=0).to_dense().any()
    # One more node, whose edges are to every node by its degree, among nodes that differ
    A = _symmetric(_random(200)).to_dense(0.0)[:197, :197]
    A = A[A.any(axis=1)][:, A.any(axis=0)]
    degrees = A.sum(axis=1)
    A = np.block([[A, 0.3 * degrees[:, None]], [0.3 * degrees, 0.09 * degrees.sum()]])
    G = ga.Graph(gb.Matrix.from_dense(A, missing_value=0))
    lengths = np.linalg.norm(ga.fast_random_projection(G, 8, steps, seed=0).to_dense(), axis=1)
    assert lengths[-1] == 0
    assert lengths[:-1] == pytest.approx(1)


def test_walks_that_end_where_matrices_are_stored_by_column(monkeypatch):
    """SuiteSparse:GraphBLAS 10.5 can crash to add to a full matrix that once had unsorted rows."""
    A = gb.Matrix.from_coo([26], [21], 1.0, nrows=40, ncols=40)
    expected = ga.fast_random_projection(A, seed=0)
    monkeypatch.setitem(gb.ss.config, "format", "by_col")
    assert ga.fast_random_projection(A.dup(), seed=0).isclose(expected)


def test_steps_that_cancel_each_other_leave_zeros():
    """From the hub of a star, one step and two lead to opposite vectors."""
    assert not ga.fast_random_projection(STAR, 8, (1, 1), seed=0).to_dense().any()
    vectors = ga.fast_random_projection(STAR, 8, (1, 1, 1), seed=0).to_dense()
    one_step = ga.fast_random_projection(STAR, 8, (1,), seed=0)
    assert one_step.to_dense() == pytest.approx(vectors, abs=1e-5)


@pytest.mark.parametrize("weight", [1e-310, 1e-300, 1e300, 1e308])
def test_a_weight_beyond_32_bits(weight):
    A = _random(50, weighted=True)
    A[0, 1] = weight
    vectors = ga.fast_random_projection(A, 8, seed=0).to_dense()
    assert vectors == pytest.approx(_expected(A, 8, (1, 1, 1), 0), abs=1e-5)


@pytest.mark.parametrize("weight", [np.nan, np.inf])
def test_a_weight_that_is_not_finite_is_refused(weight):
    A = _random(10)
    for B in [(A * weight).new(), A]:
        B[0, 1] = weight
        with pytest.raises(ValueError, match="must be finite"):
            ga.fast_random_projection(B)


def test_what_is_refused():
    with pytest.raises(ValueError, match="dim must be at least 1"):
        ga.fast_random_projection(_random(10), 0)
    with pytest.raises(TypeError):
        ga.fast_random_projection(_random(10), 2.5)
    with pytest.raises(ValueError, match="weights must not be negative"):
        ga.fast_random_projection((_random(10) * -1).new())
    with pytest.raises(ValueError, match="step_weights must be finite"):
        ga.fast_random_projection(_random(10), 4, [1, np.nan])
    with pytest.raises(MemoryError, match="A dense matrix of 10 by 1125899906842624 needs"):
        ga.fast_random_projection(_random(10), 2**50)


@pytest.mark.parametrize("weights", [(1, 1, 1), (0.1, 0.2, 0.7)])
def test_many_nodes_that_are_all_alike_get_no_noise(weights):
    n = 100_000
    rows, cols = np.repeat(np.arange(n), 3), np.tile([0, 1, 2], n)
    A = gb.Matrix.from_coo(rows, cols, np.tile(weights, n), nrows=n, ncols=n)
    assert ga.fast_random_projection(A, 4, seed=0).reduce_scalar(gb.monoid.max).get() == 0


def test_complex_weights_are_refused():
    with pytest.raises(TypeError, match="not complex"):
        ga.fast_random_projection(gb.Matrix.from_coo([0], [0], 1j))
