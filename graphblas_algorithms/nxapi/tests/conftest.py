"""Fixtures shared by the tests of several modules."""

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms.tests._graphs import native


def random_graph(seed):
    """Directed for an odd seed. Self-loops, isolated nodes, and labels out of order."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 25))
    G = nx.DiGraph() if seed % 2 else nx.Graph()
    G.add_nodes_from(f"n{i}" for i in rng.permutation(n))
    pairs = rng.integers(0, n, (int(rng.integers(0, 2 * n + 1)), 2)).tolist()
    G.add_edges_from((f"n{i}", f"n{j}") for i, j in pairs)
    return G


@pytest.fixture(params=range(16))
def graphs(request):
    """A NetworkX graph and the same graph of this backend."""
    G = random_graph(request.param)
    return G, native(G)
