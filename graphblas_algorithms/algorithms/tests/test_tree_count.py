import math
from fractions import Fraction

import numpy as np
import pytest

import graphblas_algorithms as ga


def exact(A, root):
    """The determinant for the trees that grow from `root`, without rounding."""
    A = [[Fraction(x) for x in row] for row in A.tolist()]
    nodes = [i for i in range(len(A)) if i != root]
    L = [[sum(row[j] for row in A) * (i == j) - A[i][j] for j in nodes] for i in nodes]
    result = Fraction(1)
    while L:
        pivot = next((row for row in L if row[0] != 0), None)
        if pivot is None:
            return 0
        result *= pivot[0] * (-1) ** L.index(pivot)
        L.remove(pivot)
        L = [[x - row[0] / pivot[0] * y for x, y in zip(row, pivot, strict=True)][1:] for row in L]
    return result


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
@pytest.mark.parametrize("negative", [False, True])
def test_weights_of_all_sizes(cls, negative):
    rng = np.random.default_rng(0)
    n, trees = 8, 0
    for _ in range(50):
        A = rng.integers(1, 9, (n, n)) * (rng.random((n, n)) < 0.3)
        # Negative ones are not far apart, or a determinant would lose digits
        A = A * (
            rng.choice([1, 1, 1, -1], (n, n))
            if negative
            else np.exp2(rng.integers(-60, 60, (n, n)))
        )
        if cls is ga.Graph:
            A = np.triu(A) + np.triu(A, 1).T
        i, j = np.nonzero(A if cls is ga.DiGraph else np.triu(A))
        G = cls.from_coo(i, j, A[i, j], n=n)
        root = int(rng.integers(n))
        result = ga.number_of_spanning_trees(G, root=root, weighted=True)
        expected = float(exact(A, root))
        trees += expected != 0
        tolerance = {"rel": 1e-9, "abs": 1e-9} if negative else {"rel": 1e-14, "abs": 0}
        assert result == pytest.approx(expected, **tolerance)
    assert 5 < trees < 45


@pytest.mark.parametrize("n", [20, 60, 100])
def test_the_numbering_does_not_matter(n):
    """Each node leads to the next one, and back to the three before it."""
    A = np.tri(n, k=1) - np.tri(n, k=-4) - np.eye(n)
    i, j = np.nonzero(A)
    # From the first node, the path is the only way to each of the others
    expected = {0: 1, n - 1: float(exact(A, n - 1))}
    for seed in range(4):
        order = np.random.default_rng(seed).permutation(n)
        G = ga.DiGraph.from_coo(order[i], order[j], n=n)
        for root, number in expected.items():
            result = ga.number_of_spanning_trees(G, root=int(order[root]))
            assert result == pytest.approx(number, rel=1e-12)


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_a_path_with_weights_of_all_sizes(cls):
    """It is its only tree."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        order = rng.permutation(100)
        sizes = rng.integers(-300, 300, 99)
        G = cls.from_coo(order[:-1], order[1:], np.exp2(sizes))
        try:
            expected = math.ldexp(1, int(sizes.sum()))
        except OverflowError:
            expected = math.inf
        root = int(order[0])
        result = ga.number_of_spanning_trees(G, root=root, weighted=True)
        assert result == pytest.approx(expected, rel=1e-13, abs=0)


@pytest.mark.parametrize(("n", "back"), [(40, 1e9), (400, 10), (2000, 1.5)])
def test_a_path_with_greater_weights_back(n, back):
    """Without the path to a node, what is left of the others is too small for a float."""
    for seed in range(4):
        order = np.random.default_rng(seed).permutation(n)
        if seed == 0:
            order.sort()
        elif seed == 1:
            order = np.sort(order)[::-1]
        ends = np.r_[order[:-1], order[1:]], np.r_[order[1:], order[:-1]]
        G = ga.DiGraph.from_coo(*ends, np.repeat([1.0, back], n - 1))
        result = ga.number_of_spanning_trees(G, root=int(order[0]), weighted=True)
        assert result == pytest.approx(1, rel=1e-12)
        # From the other end it is a power of `back`, above 1e350
        assert ga.number_of_spanning_trees(G, root=int(order[-1]), weighted=True) == math.inf


@pytest.mark.parametrize("loops", [False, True])
def test_complete_graphs(loops):
    i, j = np.nonzero(np.ones((9, 9)) - np.eye(9) * (not loops))
    G = ga.DiGraph.from_coo(i, j)
    assert ga.number_of_spanning_trees(G, root=3) == pytest.approx(9**7)
    assert ga.number_of_spanning_trees(ga.Graph(G.matrix)) == pytest.approx(9**7)


def test_weights_whose_sum_is_too_large():
    G = ga.Graph.from_coo([0, 1, 2], [1, 2, 0], [1e308, 1e308, 1e308])
    with pytest.raises(ValueError, match="must be finite"):
        ga.number_of_spanning_trees(G, weighted=True)
