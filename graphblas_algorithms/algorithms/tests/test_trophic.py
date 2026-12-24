import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import _linear
from graphblas_algorithms.algorithms.centrality import trophic
from graphblas_algorithms.algorithms.exceptions import (
    EmptyGraphError,
    GraphBlasAlgorithmException,
    NoPath,
)


def _web(n, seed):
    """Plants, and others that eat some of the nodes before them and few of those after."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(0.1, 5, (n, n)) * (rng.random((n, n)) < np.triu(np.full((n, n), 0.15)) + 0.02)
    A[:, : n // 5] = 0
    for v in range(n // 5, n):
        A[rng.integers(0, v), v] = 1  # so a path leads to it
    return A


@pytest.mark.parametrize("small", [0, 500])
@pytest.mark.parametrize("weighted", [True, False])
def test_the_definition(weighted, small, monkeypatch):
    monkeypatch.setattr(_linear, "_SMALL", small)
    for seed in range(5):
        A = _web(60, seed)
        G = Matrix.from_dense(A, missing_value=0)
        A = A if weighted else (A > 0) * 1.0
        level = ga.trophic_levels(G, weighted=weighted).to_dense()
        total = A.sum(axis=0)
        fed = total > 0
        assert (level[~fed] == 1).all()
        assert level[fed] == pytest.approx(1 + (level @ A)[fed] / total[fed])
        D = ga.trophic_differences(G, weighted=weighted)
        expected = np.where(A > 0, level - level[:, None], np.nan)
        assert D.to_dense(np.nan) == pytest.approx(expected, nan_ok=True)
        got = ga.trophic_incoherence_parameter(G, weighted=weighted, cannibalism=True)
        assert got == pytest.approx(np.nanstd(expected))


def test_a_long_food_chain():
    n = 20_000  # too many for a dense matrix, and too long to go along it step by step
    G = ga.DiGraph.from_coo(np.arange(n - 1), np.arange(1, n))
    assert ga.trophic_levels(G).to_dense() == pytest.approx(np.arange(1, n + 1))
    assert ga.trophic_incoherence_parameter(G) == pytest.approx(0, abs=1e-6)


def test_only_the_shares_of_the_weights_matter():
    A = _web(30, 0)
    expected = ga.trophic_levels(Matrix.from_dense(A, missing_value=0))
    for scale in [1e-300, 1e307]:
        scaled = Matrix.from_dense(A * np.r_[1.0, np.full(29, scale)], missing_value=0)
        assert ga.trophic_levels(scaled).isclose(expected)


def test_an_edge_of_weight_0_counts_as_none():
    G = ga.DiGraph.from_edges("abca", "bccd", [0, 1, 1, 0])
    with pytest.raises(NoPath, match="to 1 of the nodes, such as 'c'"):  # which eats itself too
        ga.trophic_levels(ga.DiGraph.from_edges("ac", "cc", [0, 1]))
    assert G.vector_to_dict(ga.trophic_levels(G)) == pytest.approx({"a": 1, "b": 1, "c": 3, "d": 1})
    D = ga.trophic_differences(G)
    assert D.nvals == 4
    assert D[0, 1].new() == 0


def test_who_has_no_level():
    G = ga.DiGraph.from_edges(["grass", "cat", "dog"], ["cow", "dog", "cat"])
    message = "No path leads to 2 of the nodes, such as 'cat'"
    for func in [ga.trophic_levels, ga.trophic_differences, ga.trophic_incoherence_parameter]:
        with pytest.raises(NoPath, match=message):
            func(G)
    assert ga.trophic_levels(ga.DiGraph(Matrix(bool, 0, 0))).size == 0


def test_cannibalism():
    G = ga.DiGraph.from_edges("abb", "bbc")
    assert ga.trophic_levels(G).to_dense().tolist() == pytest.approx([1, 3, 4])
    assert ga.trophic_incoherence_parameter(G) == 0
    assert ga.trophic_incoherence_parameter(G, cannibalism=True) == pytest.approx((2 / 3) ** 0.5)
    with pytest.raises(EmptyGraphError, match="no edge"):
        ga.trophic_incoherence_parameter(ga.DiGraph.from_edges("a", "a"))


@pytest.mark.parametrize(
    ("weight", "error"),
    [(-1.0, ValueError), (np.nan, ValueError), (np.inf, ValueError), (1j, TypeError)],
)
def test_weights_that_are_no_share(weight, error):
    G = ga.DiGraph.from_coo([0, 1], [1, 2], [1, weight])
    for func in [ga.trophic_levels, ga.trophic_differences, ga.trophic_incoherence_parameter]:
        with pytest.raises(error, match=r"weights must (be|not be)"):
            func(G)
        func(G, weighted=False)


@pytest.mark.parametrize("small", [0, 500])
def test_nodes_that_eat_almost_only_each_other(small, monkeypatch):
    """Two that eat each other, and very little of a plant, are some 2 * weight levels above it."""
    monkeypatch.setattr(_linear, "_SMALL", small)
    for weight in [1e6, 1e12, 1e14, 1e15, 1e16, 1e20]:
        G = ga.DiGraph.from_edges("acd", "cdc", [1, weight, weight])
        if weight < 1e13:
            expected = [1, 2 * weight + 2, 2 * weight + 3]
            assert ga.trophic_levels(G).to_dense() == pytest.approx(expected, rel=1e-3)
        else:
            for func in [ga.trophic_levels, ga.trophic_differences]:
                with pytest.raises(ValueError, match="Some levels are above 1e12"):
                    func(G)


@pytest.mark.parametrize("small", [0, 500])
def test_a_long_chain_that_feeds_on_itself(small, monkeypatch):
    """Without weights, too. Each eats the one below and three above, so levels grow by a factor."""
    monkeypatch.setattr(_linear, "_SMALL", small)
    for n, too_high in [(20, False), (30, True), (40, True)]:
        i, j = np.nonzero(np.tri(n, n, 1, bool) & ~np.tri(n, n, -4, bool) & ~np.eye(n, dtype=bool))
        G = ga.DiGraph.from_coo(i[j > 0], j[j > 0])
        if too_high:
            with pytest.raises(ValueError, match="Some levels are above 1e12"):
                ga.trophic_levels(G)
        else:
            level = ga.trophic_levels(G).to_dense()
            A = G.matrix.to_dense(0)
            assert level[1:] == pytest.approx(1 + (level @ A)[1:] / A.sum(axis=0)[1:])
            assert level.max() > 1e8


def test_too_much_work(monkeypatch):
    monkeypatch.setattr(trophic, "solve", lambda *args, **kwargs: None)
    with pytest.raises(GraphBlasAlgorithmException, match="too much memory"):
        ga.trophic_levels(ga.DiGraph.from_coo([0], [1]))
