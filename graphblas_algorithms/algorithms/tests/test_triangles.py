import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga


def _random(seed, n=30):
    """A graph with self-loops, isolated nodes, and a few dense spots, for both libraries."""
    rng = np.random.default_rng(seed)
    source, target = (n * rng.random((2, 40 + 30 * seed)) ** 1.7).astype(int)
    H = nx.empty_graph(n)
    H.add_edges_from(zip(source.tolist(), target.tolist(), strict=True))
    H.remove_edges_from(nx.selfloop_edges(H))
    return ga.Graph.from_coo(source, target, n=n), H


GRAPHS = [_random(seed) for seed in range(6)]


@pytest.mark.parametrize(("G", "H"), GRAPHS)
def test_edge_triangles(G, H):
    result = ga.edge_triangles(G)
    assert result.dtype == int
    expected = {(u, v): len(set(H[u]) & set(H[v])) for u, v in H.to_directed().edges}
    assert dict(zip(*_entries(result), strict=True)) == expected


@pytest.mark.parametrize(("G", "H"), GRAPHS)
def test_truss_number(G, H):
    result = ga.truss_number(G)
    assert result.dtype == int
    expected = dict.fromkeys(H.to_directed().edges, 2)
    k = 3
    while (truss := nx.k_truss(H, k)).size():
        expected.update(dict.fromkeys(truss.to_directed().edges, k))
        k += 1
    assert dict(zip(*_entries(result), strict=True)) == expected


@pytest.mark.parametrize(("G", "H"), GRAPHS)
def test_triangle_centrality(G, H):
    at_node = nx.triangles(H)
    expected = []
    for v in H:
        shared = {u for u in H[v] if set(H[u]) & set(H[v])}
        total = sum(at_node[u] for u in set(H[v]) - shared)
        total += sum(at_node[u] for u in shared | {v}) / 3
        expected.append(total / (sum(at_node.values()) / 3))
    assert ga.triangle_centrality(G).to_dense() == pytest.approx(expected)


def _entries(matrix):
    rows, cols, values = matrix.to_coo()
    return zip(rows.tolist(), cols.tolist(), strict=True), values.tolist()


def test_no_triangles():
    for G in [ga.Graph.from_coo([0, 1, 1], [1, 2, 1]), ga.Graph.from_coo([], [], n=3)]:
        assert not ga.edge_triangles(G).reduce_scalar().get(0)
        assert ga.truss_number(G).nvals == ga.edge_triangles(G).nvals
        assert ga.triangle_centrality(G).to_dense().tolist() == [0, 0, 0]
    G = ga.Graph.from_coo([], [], n=0)
    assert ga.truss_number(G).shape == ga.edge_triangles(G).shape == (0, 0)
    assert ga.triangle_centrality(G).size == 0


@pytest.mark.parametrize("func", [ga.edge_triangles, ga.truss_number, ga.triangle_centrality])
def test_only_undirected_graphs(func):
    A = Matrix.from_coo([0, 1], [1, 0], True)
    for G in [A, ga.DiGraph(A)]:
        with pytest.raises(TypeError, match="Expected an undirected graph"):
            func(G)
