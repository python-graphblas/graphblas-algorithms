import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import DiGraph, score_sequence
from graphblas_algorithms.interface import Dispatcher


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int64, bool])
def test_tournament_matrix_of_narrow_weights(dtype):
    low = {np.int8: -128, np.int64: -128, np.uint8: 200, bool: True}[dtype]
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, low), (0, 2, 100), (2, 1, 1)])
    H = DiGraph.from_networkx(G, weight="weight", dtype=dtype)
    expected = nx.to_numpy_array(G, dtype=dtype).astype(np.int64)
    np.testing.assert_array_equal(Dispatcher.tournament_matrix(H).toarray(), expected - expected.T)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
def test_tournament_matrix_keeps_the_type_of_other_weights(dtype):
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 0.25), (1, 0, 1.5), (2, 1, -2.0)])
    rv = Dispatcher.tournament_matrix(DiGraph.from_networkx(G, weight="weight", dtype=dtype))
    assert rv.dtype == dtype
    A = nx.to_numpy_array(G)
    np.testing.assert_array_equal(rv.toarray(), A - A.T)


@pytest.mark.parametrize(("weight", "dtype"), [(-(2**62), np.int64), (2**63 + 5, np.uint64)])
def test_tournament_matrix_of_weights_too_large(weight, dtype):
    H = DiGraph.from_networkx(
        nx.DiGraph([(0, 1, {"weight": weight})]), weight="weight", dtype=dtype
    )
    with pytest.raises(OverflowError, match="could differ by"):
        Dispatcher.tournament_matrix(H)
    H = DiGraph.from_networkx(
        nx.DiGraph([(0, 1, {"weight": 2**62 - 1})]), weight="weight", dtype=dtype
    )
    assert Dispatcher.tournament_matrix(H)[1, 0] == 1 - 2**62


def test_score_sequence():
    G = DiGraph.from_coo([0, 1, 2, 0, 1, 2], [1, 2, 0, 3, 3, 3])  # all three win against node 3
    scores = score_sequence(G)
    assert scores.tolist() == [0, 2, 2, 2]
    scores[:] = 9  # a result is the caller's to change
    assert score_sequence(G).tolist() == [0, 2, 2, 2]
