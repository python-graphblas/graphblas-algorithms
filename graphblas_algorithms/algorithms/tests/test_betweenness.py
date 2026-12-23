"""Betweenness from some sources to some targets, against the paths listed one by one."""

from itertools import pairwise, product

import networkx as nx
import numpy as np
import pytest
from graphblas import Vector

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.centrality import betweenness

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


VALUES = {0: 2.5, 1: 1, 2: 0, 4: 3, 5: 0.25, 8: 1, 11: 7}


def by_listing(G, sources, targets, values, *, weight, endpoints):
    """`(nodes, edges)`: the share of the shortest paths through each node and along each edge."""
    n = len(G)
    nodes, edges = np.zeros(n), np.zeros((n, n))
    for s, t in product(*(range(n) if x is None else x for x in (sources, targets))):
        if s == t or not nx.has_path(G, s, t):
            continue
        paths = list(nx.all_shortest_paths(G, s, t, weight=weight))
        share = (1 if values is None else values.get(s, 0)) / len(paths)
        for path in paths:
            for v in path if endpoints else path[1:-1]:
                nodes[v] += share
            for u, v in pairwise(path):
                edges[u, v] += share
                if not G.is_directed():
                    edges[v, u] += share
    return nodes, edges


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("values", [None, VALUES])
@pytest.mark.parametrize("name", LISTS)
def test_against_listed_paths(directed, weight, values, name):
    sources, targets = LISTS[name]
    for seed in range(3):
        G = nx.gnm_random_graph(12, 24 if directed else 15, seed=seed, directed=directed)
        for u, v in G.edges:
            G[u][v]["weight"] = 1 + (u * v + seed) % 3
        H = (ga.DiGraph if directed else ga.Graph).from_networkx(G, weight=weight)
        options = {"source_values": H.dict_to_vector(values)}
        for endpoints in (False, True):
            nodes, edges = by_listing(
                G, sources, targets, values, weight=weight, endpoints=endpoints
            )
            for chunksize in (2, None):
                got = ga.betweenness_centrality(
                    H, sources, targets, endpoints=endpoints, chunksize=chunksize, **options
                )
                np.testing.assert_allclose(got.to_dense(0), nodes, atol=1e-12)
        got = ga.edge_betweenness_centrality(H, sources, targets, **options)
        np.testing.assert_allclose(got.to_dense(0), edges, atol=1e-12)


def test_no_search_from_a_source_that_counts_0(monkeypatch):
    searched = []
    forward = betweenness._forward
    monkeypatch.setattr(
        betweenness, "_forward", lambda A, ids: searched.extend(ids) or forward(A, ids)
    )
    G = ga.Graph.from_networkx(nx.path_graph(5))
    ga.betweenness_centrality(G, source_values=Vector.from_coo([1, 3], [0, 2], size=5))
    assert searched == [3]


@pytest.mark.parametrize("func", [ga.betweenness_centrality, ga.edge_betweenness_centrality])
def test_complex_source_values(func):
    G = ga.Graph.from_networkx(nx.path_graph(4))
    with pytest.raises(TypeError, match="`source_values` must be real"):
        func(G, source_values=Vector(complex, 4))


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


@pytest.mark.parametrize("weighted", [False, True])
def test_every_node_has_an_entry(weighted):
    G = ga.DiGraph.from_coo([0, 1, 3], [1, 2, 4], [1, 2, 3])
    result = ga.betweenness_centrality(G, [0], weighted=weighted)
    assert result.to_dense().tolist() == [0, 1, 0, 0, 0]
