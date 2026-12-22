import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import DiGraph
from graphblas_algorithms.interface import Dispatcher


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int64, bool])
def test_tournament_matrix_of_narrow_weights(dtype):
    low = {np.int8: -128, np.int64: -128, np.uint8: 200, bool: True}[dtype]
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, low), (0, 2, 100), (2, 1, 1)])
    H = DiGraph.from_networkx(G, weight="weight", dtype=dtype)
    expected = nx.to_numpy_array(G, dtype=dtype).astype(np.int64)
    np.testing.assert_array_equal(Dispatcher.tournament_matrix(H).toarray(), expected - expected.T)
