"""Graphs on which SuiteSparse never returned from a product with a mask stored as a bitmap.

A row with more than 256 entries and a mask with few gaps are enough, so these graphs have hubs.
"""

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, semiring

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms._helpers import axb_options


@pytest.fixture
def hubs():
    """Three nodes joined to every one of 300 others, and a path among the first few."""
    G = nx.complete_bipartite_graph(3, 300)
    nx.add_path(G, range(5))
    return G


@pytest.mark.parametrize(
    "name", ["betweenness_centrality_subset", "edge_betweenness_centrality_subset"]
)
def test_betweenness_from_a_few_nodes(hubs, name):
    func = getattr(nx, name)
    expected = func(hubs, [0, 1], [3, 4], backend="networkx")
    assert func(hubs, [0, 1], [3, 4], backend="graphblas") == pytest.approx(expected)


def test_load():
    G = nx.Graph((u, v) for u in range(2) for v in range(2, 282))
    G.add_edges_from((u, v) for u in range(2, 282) for v in (282, 283))
    G.add_edges_from([(282, 284), (283, 284), (282, 285), (283, 285)])
    expected = nx.load_centrality(G, backend="networkx")
    assert nx.load_centrality(G, backend="graphblas") == pytest.approx(expected)


def test_triadic_census():
    # Nodes 1 to 220 are joined both ways, and all others point to node 0
    A = np.zeros((300, 300), int)
    A[1:221, 1:221] = 1
    np.fill_diagonal(A, 0)
    A[1:, 0] = 1
    census = ga.triadic_census(Matrix.from_dense(A, 0))
    assert census["120U"] == 220 * 219 // 2
    assert census["300"] == 220 * 219 * 218 // 6
    assert sum(census.values()) == 300 * 299 * 298 // 6


@pytest.mark.parametrize("complement", [False, True])
@pytest.mark.parametrize("sparsity", ["sparse", "bitmap", "full"])
def test_axb_options(sparsity, complement):
    n = 1000
    A = Matrix.from_coo(np.zeros(900, int), np.arange(100, n), 1.0, nrows=n, ncols=n)
    B = Matrix.from_coo([0], [0], 1.0, nrows=1, ncols=n)
    columns = np.arange(0 if sparsity == "full" else 50, n)
    M = Matrix.from_coo(np.zeros(columns.size, int), columns, 1.0, nrows=1, ncols=n)
    M.ss.config["sparsity_control"] = sparsity
    mask = ~M.S if complement else M.S
    options = axb_options(mask)
    assert bool(options) == (sparsity != "sparse" and not complement)
    C = semiring.plus_first(B @ A).new(mask=mask, **options)
    assert C.nvals == (0 if complement else 900)
