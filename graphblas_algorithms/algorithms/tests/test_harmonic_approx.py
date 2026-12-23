import numpy as np
import pytest
from graphblas import Matrix, binary, unary

import graphblas_algorithms as ga

N = 120


def _random(cls, weights=None, m=300):
    """With self-loops, and nodes that nothing reaches."""
    rng = np.random.default_rng(5)
    source, target = rng.integers(0, N, (2, m))
    values = None if weights is None else rng.choice(weights, m)
    return cls.from_coo(source, target, values, n=N, dup_op=weights and binary.min)


GRAPHS = {
    "directed": (_random(ga.DiGraph), False),
    "undirected": (_random(ga.Graph), False),
    "sparse": (_random(ga.DiGraph, m=90), False),
    "weighted, directed": (_random(ga.DiGraph, [0.0, 0.5, 2.0, 3.0]), True),
    "weighted, undirected": (_random(ga.Graph, [1, 2, 5]), True),
    "equal weights": (_random(ga.Graph, [2.5]), True),
    "weights not asked for": (_random(ga.Graph, [1, 2, 5]), False),
}
each_graph = pytest.mark.parametrize(("G", "weighted"), GRAPHS.values(), ids=GRAPHS)


def _exact(G, weighted):
    if not weighted:
        G = type(G)(unary.one(G.matrix).new())
    return ga.harmonic_centrality(G).to_dense(0)


@each_graph
@pytest.mark.parametrize("k", [N, 10**9])
def test_exact_from_every_node(G, weighted, k):
    centrality, error = ga.approximate_harmonic_centrality(G, k, weighted=weighted)
    assert centrality.to_dense() == pytest.approx(_exact(G, weighted))
    assert not error.to_dense().any()


@each_graph
def test_the_error_is_as_large_as_it_says(G, weighted):
    exact = _exact(G, weighted)
    answers = [
        ga.approximate_harmonic_centrality(G, 40, weighted=weighted, seed=seed)
        for seed in range(200)
    ]
    off = np.array([centrality.to_dense() for centrality, _ in answers]) - exact
    said = np.array([error.to_dense() for _, error in answers])
    actual, predicted = np.sqrt((off**2).mean(axis=0)), np.sqrt((said**2).mean(axis=0))
    assert actual.sum() == pytest.approx(predicted.sum(), rel=0.05)
    # The mean of 200 answers has a 14th of the error of one, so 4 of its own errors are 0.3.
    assert (np.abs(off.mean(axis=0)) <= 0.3 * actual + 1e-9).all()


def test_the_first_step_is_not_estimated():
    star = ga.DiGraph.from_coo(np.arange(1, 50), np.zeros(49, int))
    centrality, error = ga.approximate_harmonic_centrality(star, 2)
    assert centrality.to_dense().tolist() == [49] + [0] * 49
    assert not error.to_dense().any()


def test_a_matrix_is_a_directed_graph_and_a_seed_repeats():
    G = _random(ga.DiGraph)
    answer = ga.approximate_harmonic_centrality(G, 20, seed=3)
    for other in [
        ga.approximate_harmonic_centrality(G.matrix, 20, seed=3),
        ga.approximate_harmonic_centrality(G, 20, seed=np.random.default_rng(3)),
    ]:
        assert all(a.isequal(b) for a, b in zip(answer, other, strict=True))
    assert not answer.centrality.isequal(
        ga.approximate_harmonic_centrality(G, 20, seed=4).centrality
    )


@pytest.mark.parametrize("n", [0, 1, 3])
def test_no_edges(n):
    for v in ga.approximate_harmonic_centrality(Matrix(float, n, n)):
        assert v.to_dense().tolist() == [0] * n


@pytest.mark.parametrize(("k", "error"), [(1, ValueError), (-5, ValueError), (2.5, TypeError)])
def test_a_k_that_gives_no_estimate(k, error):
    with pytest.raises(error):
        ga.approximate_harmonic_centrality(_random(ga.Graph), k)


def test_complex_weights_make_no_lengths():
    A = Matrix.from_coo([0, 1], [1, 0], 1j)
    with pytest.raises(TypeError, match="not complex"):
        ga.approximate_harmonic_centrality(A, weighted=True)
    assert ga.approximate_harmonic_centrality(A, weighted=False).centrality.to_dense().tolist() == [
        1,
        1,
    ]
