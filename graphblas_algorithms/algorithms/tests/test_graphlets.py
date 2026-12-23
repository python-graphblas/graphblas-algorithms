from itertools import combinations
from math import comb

import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms import graphlets, neighborhood

# The column by the degrees within the subgraph, of all its nodes and then of the node
PLACE = {
    ((0,), 0): 0,
    ((1, 1), 1): 1,
    ((1, 1, 2), 1): 2,
    ((1, 1, 2), 2): 3,
    ((2, 2, 2), 2): 4,
    ((1, 1, 2, 2), 1): 5,
    ((1, 1, 2, 2), 2): 6,
    ((1, 1, 1, 3), 1): 7,
    ((1, 1, 1, 3), 3): 8,
    ((1, 2, 2, 3), 1): 9,
    ((1, 2, 2, 3), 2): 10,
    ((1, 2, 2, 3), 3): 11,
    ((2, 2, 2, 2), 2): 12,
    ((2, 2, 3, 3), 2): 13,
    ((2, 2, 3, 3), 3): 14,
    ((3, 3, 3, 3), 3): 15,
}


def count_by_hand(A):
    n = len(A)
    counts = np.zeros((n, 16), int)
    for size in range(1, 5):
        for nodes in combinations(range(n), size):
            degrees = A[np.ix_(nodes, nodes)].sum(axis=1).tolist()
            for node, degree in zip(nodes, degrees, strict=True):
                place = PLACE.get((tuple(sorted(degrees)), degree))
                if place is not None:
                    counts[node, place] += 1
    return counts


@pytest.mark.parametrize("chunk", [1, 20, 2**22])
@pytest.mark.parametrize("density", [0.15, 0.4, 0.7, 0.95])
def test_as_counted_by_hand(density, chunk, monkeypatch):
    monkeypatch.setattr(neighborhood, "_PAIRS_PER_CHUNK", chunk)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        A = np.triu(rng.random((11, 11)) < density, 1)
        loops = np.diag(rng.random(11) < 0.3)
        weights = rng.choice([0.0, -1.5, np.nan], size=A.shape)
        G = ga.Graph.from_coo(*np.nonzero(A | loops), weights[A | loops], n=11)
        counts = ga.graphlet_counts(G)
        assert counts.dtype == "INT64"
        assert counts.nvals == 11 * 16
        np.testing.assert_array_equal(counts.to_dense(), count_by_hand(A | A.T))


def test_a_hub():
    """The center of a wheel, whose row is longer than 256."""
    m = 600
    rim = np.arange(m)
    G = ga.Graph.from_coo(np.append(rim, rim), np.append((rim + 1) % m, np.full(m, m)))
    stars = comb(m, 3) - m - m * (m - 4)
    expected = [1, m, 0, comb(m, 2) - m, m, 0, 0, 0, stars, 0, 0, m * (m - 4), 0, 0, m, 0]
    assert ga.graphlet_counts(G)[m, :].new().to_dense().tolist() == expected


def test_no_nodes_and_no_edges():
    assert ga.graphlet_counts(ga.Graph(Matrix(int, 0, 0))).shape == (0, 16)
    counts = ga.graphlet_counts(ga.Graph(Matrix(int, 2, 2)))
    assert counts.to_dense().tolist() == [[1] + [0] * 15] * 2


def test_no_count_is_larger_than_those_looked_at_for_overflow():
    """Each of the others is at most one of them, whatever the graph."""
    contains = np.eye(16, dtype=int)
    for i, row in graphlets._CONTAINS.items():
        contains[i, list(row)] = list(row.values())
    looked_at = [2, 3, 5, 6, 7, 8]
    for place in range(4, 16):
        assert (contains[looked_at] >= contains[place]).all(axis=1).any(), place


def test_overflow(monkeypatch):
    """A star with as many leaves as fit takes seconds, so look at the arithmetic."""
    A = Matrix(bool, 1, 1)
    none = np.zeros(1, np.uint64)
    for leaves in [0, 1, 2, 3, 3_400_000, 3_810_778, 3_810_779]:
        exact = graphlets._from_degrees(A, np.array([leaves], np.uint64), none)[8]
        assert exact.tolist() == [comb(leaves, 3)]
        assert comb(leaves, 3) < 2**63
    assert comb(3_810_780, 3) >= 2**63
    estimate = graphlets._from_degrees(A, np.array([3_810_780.0]), none.astype(float))[8]
    assert estimate[0] >= 2**63

    G = ga.Graph.from_edges("a", "b")
    monkeypatch.setattr(graphlets, "_from_degrees", lambda *args: {8: np.array([2.0**63])})
    with pytest.raises(OverflowError, match="subgraphs of one kind"):
        ga.graphlet_counts(G)
