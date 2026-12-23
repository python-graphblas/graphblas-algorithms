"""Betweenness from some sources to some targets, against the paths listed one by one."""

from itertools import pairwise, product

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga

LISTS = {
    "all": (None, None),
    "few sources": ([0, 3], None),
    "few targets": (None, [2, 9]),
    "fewer targets": ([0, 1, 2, 3, 4], [4, 7]),
    "fewer sources": ([4, 7], [0, 1, 2, 3, 4]),
    "a source twice": ([5, 5, 1], [0, 1, 2, 6]),
    "a target twice": ([0, 1, 2, 6, 8], [5, 5, 1]),
    "no targets": ([0, 1], []),
    "no sources": ([], [0, 1]),
}


def by_listing(G, sources, targets, *, weight, endpoints):
    """`(nodes, edges)`: the share of the shortest paths through each node and along each edge."""
    n = len(G)
    nodes, edges = np.zeros(n), np.zeros((n, n))
    for s, t in product(*(range(n) if x is None else x for x in (sources, targets))):
        if s == t or not nx.has_path(G, s, t):
            continue
        paths = list(nx.all_shortest_paths(G, s, t, weight=weight))
        for path in paths:
            for v in path if endpoints else path[1:-1]:
                nodes[v] += 1 / len(paths)
            for u, v in pairwise(path):
                edges[u, v] += 1 / len(paths)
                if not G.is_directed():
                    edges[v, u] += 1 / len(paths)
    return nodes, edges


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("name", LISTS)
def test_against_listed_paths(directed, weight, name):
    sources, targets = LISTS[name]
    for seed in range(3):
        G = nx.gnm_random_graph(12, 24 if directed else 15, seed=seed, directed=directed)
        for u, v in G.edges:
            G[u][v]["weight"] = 1 + (u * v + seed) % 3
        H = (ga.DiGraph if directed else ga.Graph).from_networkx(G, weight=weight)
        for endpoints in (False, True):
            nodes, edges = by_listing(G, sources, targets, weight=weight, endpoints=endpoints)
            for chunksize in (2, None):
                got = ga.betweenness_centrality(
                    H, sources, targets, endpoints=endpoints, chunksize=chunksize
                )
                np.testing.assert_allclose(got.to_dense(0), nodes, atol=1e-12)
        got = ga.edge_betweenness_centrality(H, sources, targets)
        np.testing.assert_allclose(got.to_dense(0), edges, atol=1e-12)


@pytest.mark.parametrize("func", [ga.betweenness_centrality, ga.edge_betweenness_centrality])
@pytest.mark.parametrize("weights", [None, [1, 2, 2, 1]])
def test_what_sources_and_targets_can_be(func, weights):
    G = ga.Graph.from_edges(["a", "b", "c", "b"], ["b", "c", "d", "d"], weights)
    expected = func(G, ["a", "b"], ["d"])
    assert expected.nvals
    assert func(G, G.list_to_vector(["a", "b"]), G.list_to_vector(["d"])).isequal(expected)
    assert func(G, iter(["a", "b"]), iter(["d"])).isequal(expected)
    for lists in [(["a"], ["who"]), (["who"], ["a"])]:
        with pytest.raises(KeyError, match="who"):
            func(G, *lists)
