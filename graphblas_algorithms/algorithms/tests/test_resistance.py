import numpy as np
import pytest
from graphblas import Matrix, binary

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.exceptions import ConvergenceFailure

N = 50


def _random(weights=None, m=70):
    """In several pieces, with self-loops and isolated nodes."""
    rng = np.random.default_rng(8)
    source, target = rng.integers(0, N, (2, m))
    values = None if weights is None else rng.choice(weights, m)
    return ga.Graph.from_coo(source, target, values, n=N, dup_op=weights and binary.min)


def _by_definition(G, weighted, conductance):
    """From the pseudo-inverse of the Laplacian, NaN between pieces."""
    A = G.matrix.to_dense(np.nan)
    np.fill_diagonal(A, np.nan)
    if not weighted:
        A = A * 0 + 1
    C = np.nan_to_num(A if conductance else 1 / A)
    P = np.linalg.pinv(np.diag(C.sum(axis=0)) - C, hermitian=True)
    d = P.diagonal()
    label = ga.component_labels(G).to_dense()
    return np.where(label[:, None] == label, d[:, None] + d - 2 * P, np.nan)


KINDS = {
    "unweighted": (_random(), False, False),
    "weights not asked for": (_random([1, 2, 5]), False, False),
    "resistances": (_random([1, 2, 5]), True, False),
    "conductances": (_random([0.5, 1.0, 40.0]), True, True),
}
each_kind = pytest.mark.parametrize(("G", "weighted", "conductance"), KINDS.values(), ids=KINDS)


@each_kind
def test_against_the_definition(G, weighted, conductance):
    expected = _by_definition(G, weighted, conductance)
    assert np.isnan(expected).any()
    options = {"weighted": weighted, "conductance": conductance}
    R = ga.all_pairs_effective_resistance(G, **options)
    assert R.to_dense(np.nan) == pytest.approx(expected, nan_ok=True, abs=1e-12)
    pairs = np.random.default_rng(0).integers(0, N, (300, 2))
    r = ga.effective_resistance(G, pairs.tolist(), tol=1e-10, **options).to_dense(np.nan)
    assert r == pytest.approx(expected[tuple(pairs.T)], nan_ok=True, rel=1e-9)


@pytest.mark.parametrize("unit", [1e-12, 1e12])
def test_the_unit_of_the_weights_does_not_matter(unit):
    G = _random([1, 2, 5])
    H = ga.Graph(binary.times(G.matrix, unit).new(float))
    options = {"weighted": True}
    expected = ga.all_pairs_effective_resistance(G, **options).to_dense(np.nan) * unit
    result = ga.all_pairs_effective_resistance(H, **options).to_dense(np.nan)
    assert result == pytest.approx(expected, nan_ok=True, rel=1e-12, abs=0)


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


@pytest.mark.parametrize("G", [_grid(30), _barbell()], ids=["grid", "barbell"])
@pytest.mark.parametrize("tol", [1e-2, 1e-4, 1e-8])
def test_the_error_is_within_tol_and_below(G, tol):
    exact = ga.all_pairs_effective_resistance(G, weighted=True).to_dense()
    pairs = np.random.default_rng(1).choice(len(G), (40, 2), replace=False)
    r = ga.effective_resistance(G, pairs.tolist(), weighted=True, tol=tol).to_dense()
    more = exact[tuple(pairs.T)] / r - 1
    assert more.min() >= -1e-10
    assert more.max() <= tol


def test_resistors_in_series_and_in_parallel():
    path = ga.Graph.from_coo([0, 1, 2], [1, 2, 3], [1.0, 2.0, 4.0], id_to_key=["a", "b", "c", "d"])
    r = ga.effective_resistance(path, [("a", "d"), ("d", "b"), ("c", "c")], weighted=True)
    assert r.to_dense() == pytest.approx([7, 6, 0])
    cycle = ga.Graph.from_coo([0, 1, 2, 3], [1, 2, 3, 0])
    assert ga.effective_resistance(cycle, [(0, 2), (0, 1)]).to_dense() == pytest.approx([1, 3 / 4])
    with pytest.raises(KeyError, match="e"):
        ga.effective_resistance(path, [("a", "e")])


def test_too_few_steps():
    G = _grid(30)
    pairs = [(0, 1), (0, 0), (5, 899)]
    exact = ga.effective_resistance(G, pairs, tol=1e-10)
    with pytest.raises(ConvergenceFailure) as info:
        ga.effective_resistance(G, pairs, max_iter=20)
    so_far = info.value.result.to_dense()
    assert info.value.iterations == 20
    assert so_far[1] == 0
    assert (so_far[[0, 2]] < exact.to_dense()[[0, 2]]).all()
    assert ga.effective_resistance(G, pairs, max_iter=20, tol=None).isclose(info.value.result)


def test_nothing_to_do():
    G = _random()
    assert ga.effective_resistance(G, []).size == 0
    empty = ga.Graph(Matrix(float, 0, 0))
    assert ga.all_pairs_effective_resistance(empty).shape == (0, 0)
    alone = ga.Graph(Matrix(float, 2, 2))
    assert ga.effective_resistance(alone, [(0, 1), (1, 1)]).to_dense(-1).tolist() == [-1, 0]


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_weights_that_are_no_resistance(bad):
    G = ga.Graph.from_coo([0, 1], [1, 2], [bad, 1.0])
    with pytest.raises(ValueError, match="positive and finite"):
        ga.effective_resistance(G, [(0, 1)], weighted=True)
    with pytest.raises(ValueError, match="positive and finite"):
        ga.all_pairs_effective_resistance(G, weighted=True, conductance=True)
    r = ga.effective_resistance(G, [(0, 2)], weighted=False)
    assert r.to_dense() == pytest.approx([2])


def test_a_directed_graph_is_refused():
    A = Matrix.from_coo([0], [1], 1, nrows=2, ncols=2)
    for G in [A, ga.DiGraph(A)]:
        with pytest.raises(TypeError, match="undirected"):
            ga.effective_resistance(G, [(0, 1)])


@pytest.mark.parametrize("conductance", [False, True])
def test_complex_weights_are_refused(conductance):
    G = ga.Graph.from_coo([0, 1], [1, 2], [1 + 1j, 2 + 5j])
    for call in [
        lambda **kw: ga.effective_resistance(G, [(0, 2)], **kw),
        lambda **kw: ga.all_pairs_effective_resistance(G, **kw),
    ]:
        with pytest.raises(TypeError, match="not complex"):
            call(weighted=True, conductance=conductance)


@pytest.mark.parametrize("pairs", [(0, 1), ("a", "b"), ("ab", "cd"), [(0, 1, 2)], [(0,)]])
def test_one_pair_that_is_not_in_a_list(pairs):
    with pytest.raises(ValueError, match="pairs must be a list such as"):
        ga.effective_resistance(ga.Graph.from_coo([0, 1], [1, 2]), pairs)


def test_nodes_that_are_tuples():
    G = ga.Graph.from_edges([(0, 0), (0, 1)], [(0, 1), (1, 1)])
    assert ga.effective_resistance(G, [((0, 0), (1, 1))]).to_dense() == pytest.approx([2])
    with pytest.raises(ValueError, match="pairs must be a list such as"):
        ga.effective_resistance(G, ((0, 0), (1, 1)))


def test_pairs_as_an_array():
    G = ga.Graph.from_coo([0, 1], [1, 2])
    pairs = np.array([[0, 2], [0, 1]])
    assert ga.effective_resistance(G, pairs).to_dense() == pytest.approx([2, 1])
