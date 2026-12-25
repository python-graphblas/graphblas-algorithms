import numpy as np
import pytest
from graphblas import Matrix, binary

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import _chunks, _elimination, resistance
from graphblas_algorithms.algorithms._elimination import Factors
from graphblas_algorithms.algorithms.exceptions import ConvergenceFailure

N = 50


def _random(weights=None, m=70):
    """In several pieces, with self-loops and isolated nodes."""
    rng = np.random.default_rng(8)
    source, target = rng.integers(0, N, (2, m))
    values = None if weights is None else rng.choice(weights, m)
    return ga.Graph.from_coo(source, target, values, n=N, dup_op=weights and binary.min)


def _by_definition(G, weighted, conductance):
    """From the inverse of the Laplacian, NaN between pieces.

    1 is added between all nodes of a piece. That adds the same number to all their entries in the
    pseudo-inverse, and cancels. `np.linalg.pinv` is less exact if the weights are uneven.
    """
    A = G.matrix.to_dense(np.nan)
    np.fill_diagonal(A, np.nan)
    if not weighted:
        A = A * 0 + 1
    C = np.nan_to_num(A if conductance else 1 / A)
    label = ga.component_labels(G).to_dense()
    same = label[:, None] == label
    P = np.linalg.inv(np.diag(C.sum(axis=0)) - C + same)
    d = P.diagonal()
    return np.where(same, d[:, None] + d - 2 * P, np.nan)


KINDS = {
    "unweighted": (_random(), False, False),
    "weights not asked for": (_random([1, 2, 5]), False, False),
    "resistances": (_random([1, 2, 5]), True, False),
    "conductances": (_random([0.5, 1.0, 40.0]), True, True),
}
each_kind = pytest.mark.parametrize(("G", "weighted", "conductance"), KINDS.values(), ids=KINDS)


@each_kind
@pytest.mark.parametrize("rows_at_a_time", [7, 512])
def test_against_the_definition(G, weighted, conductance, rows_at_a_time, monkeypatch):
    monkeypatch.setattr(resistance, "_ROWS", rows_at_a_time)
    expected = _by_definition(G, weighted, conductance)
    assert np.isnan(expected).any()
    options = {"weighted": weighted, "conductance": conductance}
    R = ga.all_pairs_effective_resistance(G, **options)
    assert R.to_dense(np.nan) == pytest.approx(expected, nan_ok=True, abs=1e-12)
    assert R.isequal(R.T)
    assert not R.diag().to_dense().any()
    pairs = np.random.default_rng(0).integers(0, N, (60, 2))
    r = ga.effective_resistance(G, *pairs.T, tol=1e-10, **options)
    assert r == pytest.approx(np.nan_to_num(expected[tuple(pairs.T)], nan=np.inf), rel=1e-9)


@each_kind
def test_the_sum_of_all_pairs(G, weighted, conductance):
    options = {"weighted": weighted, "conductance": conductance}
    assert ga.effective_graph_resistance(G, **options) == np.inf
    label = ga.component_labels(G).to_dense()
    G = G.subgraph(np.flatnonzero(label == np.bincount(label).argmax()).tolist())
    assert 20 < len(G) < N
    expected = _by_definition(G, weighted, conductance).sum() / 2
    assert ga.effective_graph_resistance(G, **options) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("weighted", [False, True])
def test_kemeny_constant_by_hitting_times(weighted):
    """From each node the same, also with the self-loops that `_random` has."""
    G = _random([0.5, 1.0, 40.0])
    assert ga.kemeny_constant(G, weighted=weighted) == np.inf
    label = ga.component_labels(G).to_dense()
    G = G.subgraph(np.flatnonzero(label == np.bincount(label).argmax()).tolist())
    A = G.matrix.to_dense(0.0)
    assert A.diagonal().any()
    if not weighted:
        A = (A != 0).astype(float)
    n, degrees = len(A), A.sum(axis=1)
    steps = np.zeros((n, n))  # from `i` until the walk is at `j`
    for j in range(n):
        others = np.arange(n) != j
        P = (A / degrees[:, None])[np.ix_(others, others)]
        steps[others, j] = np.linalg.solve(np.eye(n - 1) - P, np.ones(n - 1))
    expected = steps @ (degrees / degrees.sum())
    assert expected == pytest.approx(expected[0])
    result = ga.kemeny_constant(G, weighted=weighted)
    assert result == pytest.approx(expected[0], rel=1e-10)


@pytest.mark.parametrize("loop", [0, 1, 1e8, 1e16, 1e200, 1e300])
def test_kemeny_constant_with_a_heavy_self_loop(loop):
    """The walk is nearly always at 1, and takes one step to get there, or two from 2."""
    G = ga.Graph.from_coo([0, 1], [1, 1], [1.0, loop])
    assert ga.kemeny_constant(G) == pytest.approx(1 / (1 + 1 / (1 + loop)), rel=1e-12)
    G = ga.Graph.from_coo([0, 1, 1], [1, 2, 1], [1.0, 1.0, loop])
    # The sum over pairs of both degrees and the resistance, over the sum of the degrees
    expected = (2 * (2 + loop) + 2) / (4 + loop)
    assert ga.kemeny_constant(G) == pytest.approx(expected, rel=1e-12)
    G = ga.Graph.from_coo([0, 0, 1], [1, 0, 1], [1.0, loop, loop])
    assert ga.kemeny_constant(G) == pytest.approx((1 + loop) / 2, rel=1e-12)
    # The share of the walk's time at 0 is less than a float can hold
    G = ga.Graph.from_coo([0, 1], [1, 1], [1e-200, 1e200])
    with pytest.raises(ValueError, match="so many orders of magnitude"):
        ga.kemeny_constant(G)


def test_one_number_for_small_graphs():
    in_series = ga.Graph.from_coo([0, 1], [1, 2], [1.0, 2.0])
    assert ga.effective_graph_resistance(in_series) == pytest.approx(1 + 2 + 3)
    for func in [ga.effective_graph_resistance, ga.kemeny_constant]:
        for loops in [[], [0]]:
            assert func(ga.Graph.from_coo(loops, loops, n=1)) == 0
        with pytest.raises(ga.exceptions.PointlessConcept):
            func(ga.Graph(Matrix(float, 0, 0)))
        with pytest.raises(ValueError, match="positive and finite"):
            func(ga.Graph.from_coo([0, 0], [1, 2], [1, np.inf]))
    with pytest.raises(ValueError, match="positive and finite"):
        ga.kemeny_constant(ga.Graph.from_coo([0, 0], [1, 0], [1, np.nan]))


def test_a_dense_matrix_that_does_not_fit(monkeypatch):
    monkeypatch.setattr(_chunks, "_memory", lambda: 8 * 100**2)
    for n, fits in [(100, True), (101, False)]:
        G = ga.Graph.from_coo(range(n - 1), range(1, n))
        for func in [
            ga.all_pairs_effective_resistance,
            ga.effective_graph_resistance,
            ga.kemeny_constant,
        ]:
            if fits:
                func(G)
            else:
                with pytest.raises(MemoryError, match="A dense matrix of 101 by 101"):
                    func(G)


@pytest.mark.parametrize("unit", [1e-12, 1e12])
def test_the_unit_of_the_weights_does_not_matter(unit):
    G = _random([1, 2, 5])
    H = ga.Graph(binary.times(G.matrix, unit).new(float))
    options = {"weighted": True}
    expected = ga.all_pairs_effective_resistance(G, **options).to_dense(np.nan) * unit
    result = ga.all_pairs_effective_resistance(H, **options).to_dense(np.nan)
    assert result == pytest.approx(expected, nan_ok=True, rel=1e-12, abs=0)


def test_weights_that_differ_much():
    for power in range(16):
        weak, strong = 10.0**-power, 10.0**power
        G = ga.Graph.from_coo([0, 1, 2], [1, 2, 3], [weak, strong, weak])
        if power < 7:
            R = ga.all_pairs_effective_resistance(G).to_dense()
            two, three = weak + strong, weak + strong + weak  # in series
            expected = [
                [0, weak, two, three],
                [weak, 0, strong, two],
                [two, strong, 0, weak],
                [three, two, weak, 0],
            ]
            assert pytest.approx(np.array(expected), rel=1e-3, abs=0) == R
        else:
            with pytest.raises(ValueError, match="orders of magnitude"):
                ga.all_pairs_effective_resistance(G)


def test_strengths_that_add_up_to_infinity():
    G = ga.Graph.from_coo([0, 1, 0], [1, 2, 2], 1e308)
    for func in [ga.all_pairs_effective_resistance, ga.current_flow_closeness_centrality]:
        with pytest.raises(ValueError, match="more than a float can hold"):
            func(G, conductance=True)


def test_components_with_weights_of_their_own():
    unit = np.array([1e-12, 1.0, 1e12])
    G = ga.Graph.from_coo([0, 1, 3, 4, 6, 7], [1, 2, 4, 5, 7, 8], np.repeat(unit, 2), n=10)
    path = abs(np.subtract.outer(np.arange(3), np.arange(3)))
    expected = np.full((10, 10), np.nan)
    for i in range(3):
        piece = slice(3 * i, 3 * i + 3)
        expected[piece, piece] = path * unit[i]
    expected[9, 9] = 0
    R = ga.all_pairs_effective_resistance(G).to_dense(np.nan)
    assert pytest.approx(expected, nan_ok=True, rel=1e-12, abs=0) == R


def _grid(m):
    i = np.arange(m * m).reshape(m, m)
    source, target = (
        np.r_[i[:, :-1].ravel(), i[:-1].ravel()],
        np.r_[i[:, 1:].ravel(), i[1:].ravel()],
    )
    return ga.Graph.from_coo(source, target, np.random.default_rng(0).uniform(0.2, 1, len(source)))


def _barbell():
    """Two dense groups joined by a long path, on which the steps gain nothing for a while."""
    source, target = np.triu_indices(20, 1)
    path = np.arange(19, 80)
    return ga.Graph.from_coo(np.r_[source, source + 80, path], np.r_[target, target + 80, path + 1])


@pytest.fixture(params=["steps", "factors"])
def way(request, monkeypatch):
    monkeypatch.setattr(Factors, "take_less", lambda *_, **__: request.param == "factors")
    return request.param


@pytest.mark.parametrize("G", [_grid(30), _barbell()], ids=["grid", "barbell"])
@pytest.mark.parametrize("tol", [1e-2, 1e-4, 1e-8])
def test_the_error_is_within_tol_and_below(G, tol, way):
    exact = ga.all_pairs_effective_resistance(G, weighted=True).to_dense()
    pairs = np.random.default_rng(1).choice(len(G), (15, 2), replace=False)
    r = ga.effective_resistance(G, *pairs.T, weighted=True, tol=tol)
    more = exact[tuple(pairs.T)] / r - 1
    assert more.min() >= -1e-10
    assert more.max() <= tol
    if way == "factors":  # but for the first and the last, which may need few steps
        assert more[1:-1].max() <= 1e-12


@pytest.mark.usefixtures("way")
def test_components_and_isolated_nodes():
    G = ga.Graph.from_coo([0, 1, 4, 5, 6, 4], [1, 2, 5, 6, 7, 7], [1.0, 2, 1, 1, 1, 1], n=10)
    r = ga.effective_resistance(G, [0, 4, 0, 4, 9, 9], [2, 7, 4, 6, 9, 3])
    assert r == pytest.approx([3, 3 / 4, np.inf, 1, 0, np.inf], rel=1e-6)


@pytest.mark.parametrize("bad", [np.nan, 0, 0.9, RuntimeError, MemoryError])
def test_steps_if_the_factors_are_no_good(bad, monkeypatch):
    G = _grid(60)
    pairs = [0] * 20, np.arange(100, 120)
    with monkeypatch.context() as patch:
        patch.setattr(Factors, "take_less", lambda *_, **__: False)
        by_steps = ga.effective_resistance(G, *pairs)
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        if isinstance(bad, type):
            raise bad
        return bad * args[1]

    if isinstance(bad, type):
        monkeypatch.setattr(_elimination, "splu", fail)
    else:
        monkeypatch.setattr(Factors, "solve", fail)
    # Closer than factors would come: those differ from the steps by 1e-7
    assert ga.effective_resistance(G, *pairs) == pytest.approx(by_steps, rel=1e-12)
    assert 1 <= len(calls) <= 5  # by the first pair, and not again


@pytest.mark.parametrize("heavy", [1, 2.0**20, 2.0**-20, 2.0**60])
def test_factors_beside_a_component_of_other_weights(heavy):
    n = 30_000
    path = np.arange(n - 1)
    weights = np.r_[np.ones(n - 1), heavy]
    G = ga.Graph.from_coo(np.r_[path, n], np.r_[path + 1, n + 1], weights)
    pairs = [0, 1, n], [n - 1, n - 2, n + 1]
    r = ga.effective_resistance(G, *pairs, conductance=True)
    assert r == pytest.approx([n - 1, n - 3, 1 / heavy], rel=1e-6)
    r = ga.effective_resistance(G, *pairs, conductance=True, tol=1e-12)
    assert r == pytest.approx([n - 1, n - 3, 1 / heavy], rel=1e-10)


def test_factors_at_nodes_with_many_edges():
    """The sum over the edges of a hub would lose too many digits."""
    leaves, length = 50_000, 1000
    ends = [length, length + leaves]  # before the leaves of either hub
    G = ga.Graph.from_coo(
        np.r_[np.arange(length), np.zeros(leaves, int), np.full(leaves, length)],
        np.r_[np.arange(1, length + 1), 1 + np.arange(ends[0], ends[1] + leaves)],
    )
    r = ga.effective_resistance(G, [ends[0] + 1, 0, 5], [ends[1] + 1, length, 700], tol=1e-10)
    assert r == pytest.approx([length + 2, length, 695], rel=1e-9)


def test_which_way(monkeypatch):
    """A grid has small factors and needs many steps. In a random graph it is the other way."""
    solve, splu, done = Factors.solve, _elimination.splu, []
    monkeypatch.setattr(Factors, "solve", lambda self, b: done.append("solve") or solve(self, b))
    make = lambda *args, **kw: done.append("make") or splu(*args, **kw)  # noqa: E731
    monkeypatch.setattr(_elimination, "splu", make)
    ga.effective_resistance(_grid(60), 0, np.arange(1, 21))
    # The last ones too, for which alone it would not be worth it
    assert done == ["make"] + ["solve"] * 20
    done.clear()
    n = 5000  # a tree of depth 20 or so, in which a pair takes hundreds of steps
    tree = ga.Graph.from_coo(np.arange(1, n), np.random.default_rng(0).integers(0, np.arange(1, n)))
    ga.effective_resistance(tree, 0, n - 1)
    assert done == ["make", "solve"]
    done.clear()
    random = ga.Graph.from_coo(*np.random.default_rng(0).integers(0, 3600, (2, 20_000)))
    ga.effective_resistance(random, 0, [1, 2, 3])
    # Deep, but not for two leaves of the star
    path = np.arange(3000, 5000)
    star_and_path = ga.Graph.from_coo(np.r_[np.zeros(3000, int), path], np.r_[1:3001, path + 1])
    ga.effective_resistance(star_and_path, 1, 2)
    assert done == []


def test_the_first_pair_tells_how_long_the_others_take(monkeypatch):
    looks = {}

    def take_less(self, time, solutions):
        looks.setdefault(solutions, time)

    monkeypatch.setattr(Factors, "take_less", take_less)
    ga.effective_resistance(_grid(30), [0] * 4, [899] * 4)
    assert list(looks) == [4, 3, 2, 1]
    per_pair = np.array([time / left for left, time in looks.items()])
    assert per_pair[1:] == pytest.approx(per_pair[1])
    assert per_pair[0] != pytest.approx(per_pair[1])


def test_resistors_in_series_and_in_parallel():
    path = ga.Graph.from_coo([0, 1, 2], [1, 2, 3], [1.0, 2.0, 4.0], id_to_key=["a", "b", "c", "d"])
    r = ga.effective_resistance(path, ["a", "d", "c"], ["d", "b", "c"], weighted=True)
    assert r == pytest.approx([7, 6, 0])
    assert ga.effective_resistance(path, "a", "d") == pytest.approx(7)
    assert ga.effective_resistance(path, "a", ["c", "a"]) == pytest.approx([3, 0])
    assert ga.effective_resistance(path, ["c", "a"], "a") == pytest.approx([3, 0])
    cycle = ga.Graph.from_coo([0, 1, 2, 3], [1, 2, 3, 0])
    assert ga.effective_resistance(cycle, 0, [2, 1]) == pytest.approx([1, 3 / 4])
    with pytest.raises(KeyError, match="e"):
        ga.effective_resistance(path, "a", "e")


def test_too_few_steps(monkeypatch):
    monkeypatch.setattr(Factors, "take_less", lambda *_, **__: False)
    G = _grid(30)
    pairs = [0, 0, 5], [1, 0, 899]
    exact = ga.effective_resistance(G, *pairs, tol=1e-10)
    with pytest.raises(ConvergenceFailure) as info:
        ga.effective_resistance(G, *pairs, max_iter=20)
    so_far = info.value.result
    assert info.value.iterations == 20
    assert so_far[1] == 0
    assert (so_far[[0, 2]] < exact[[0, 2]]).all()
    assert ga.effective_resistance(G, *pairs, max_iter=20, tol=None) == pytest.approx(so_far)
    with pytest.raises(ConvergenceFailure) as info:
        ga.effective_resistance(G, 5, 899, max_iter=20)
    assert info.value.result == pytest.approx(so_far[2])


@pytest.mark.parametrize("tol", [None, 0])
def test_no_step_adds_up_what_rounding_left(tol):
    for n in range(3, 30):
        cycle = ga.Graph.from_coo(np.arange(n), np.arange(1, n + 1) % n)
        result = ga.effective_resistance(cycle, 0, 1, tol=tol, max_iter=300)
        assert result == pytest.approx(1 - 1 / n, rel=1e-12)


@pytest.mark.parametrize("n", [66, 67, 70, 100])
def test_exact_at_a_step_without_a_check(n):
    path = ga.Graph.from_coo(np.arange(n - 1), np.arange(1, n))
    assert ga.effective_resistance(path, 0, n - 1) == pytest.approx(n - 1, rel=1e-12)


def test_nothing_to_do():
    G = _random()
    assert ga.effective_resistance(G, [], []).shape == (0,)
    empty = ga.Graph(Matrix(float, 0, 0))
    assert ga.all_pairs_effective_resistance(empty).shape == (0, 0)
    alone = ga.Graph(Matrix(float, 2, 2))
    assert ga.effective_resistance(alone, 1, [0, 1]).tolist() == [np.inf, 0]
    assert ga.effective_resistance(alone, 0, 1) == np.inf


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_weights_that_are_no_resistance(bad):
    G = ga.Graph.from_coo([0, 1], [1, 2], [bad, 1.0])
    with pytest.raises(ValueError, match="positive and finite"):
        ga.effective_resistance(G, 0, 1, weighted=True)
    with pytest.raises(ValueError, match="positive and finite"):
        ga.all_pairs_effective_resistance(G, weighted=True, conductance=True)
    assert ga.effective_resistance(G, 0, 2, weighted=False) == pytest.approx(2)


def test_a_directed_graph_is_refused():
    A = Matrix.from_coo([0], [1], 1, nrows=2, ncols=2)
    for G in [A, ga.DiGraph(A)]:
        with pytest.raises(TypeError, match="undirected"):
            ga.effective_resistance(G, 0, 1)


@pytest.mark.parametrize("conductance", [False, True])
def test_complex_weights_are_refused(conductance):
    G = ga.Graph.from_coo([0, 1], [1, 2], [1 + 1j, 2 + 5j])
    for call in [
        lambda **kw: ga.effective_resistance(G, 0, 2, **kw),
        lambda **kw: ga.all_pairs_effective_resistance(G, **kw),
    ]:
        with pytest.raises(TypeError, match="not complex"):
            call(weighted=True, conductance=conductance)


def test_lists_of_two_lengths():
    with pytest.raises(ValueError, match="u has 1 nodes and v has 2"):
        ga.effective_resistance(ga.Graph.from_coo([0, 1], [1, 2]), [0], [1, 2])


def test_nodes_that_are_tuples():
    G = ga.Graph.from_edges([(0, 0), (0, 1)], [(0, 1), (1, 1)])
    assert ga.effective_resistance(G, (0, 0), (1, 1)) == pytest.approx(2)
    assert ga.effective_resistance(G, (0, 0), [(1, 1), (0, 1)]) == pytest.approx([2, 1])
