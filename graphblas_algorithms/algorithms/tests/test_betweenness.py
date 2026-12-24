"""Betweenness from some sources to some targets, against the paths listed one by one."""

from itertools import pairwise, product

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, Vector, binary

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.centrality import _betweenness_weighted, betweenness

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


def by_listing(G, sources, targets, values, *, weight):
    """The share of the shortest paths through each node, also with their ends, and on each edge."""
    n = len(G)
    between, on_path, edges = np.zeros(n), np.zeros(n), np.zeros((n, n))
    for s, t in product(*(range(n) if x is None else x for x in (sources, targets))):
        if s == t or not nx.has_path(G, s, t):
            continue
        paths = list(nx.all_shortest_paths(G, s, t, weight=weight))
        share = (1 if values is None else values.get(s, 0)) / len(paths)
        for path in paths:
            between[path[1:-1]] += share
            on_path[path] += share
            for u, v in pairwise(path):
                edges[u, v] += share
                if not G.is_directed():
                    edges[v, u] += share
    return between, on_path, edges


@pytest.fixture(
    params=[(900, 900), (2, 900), (0, 1)], ids=["in floats", "with levels scaled", "in bands"]
)
def way_to_count(request, monkeypatch):
    for module, band in zip((betweenness, _betweenness_weighted), request.param, strict=True):
        monkeypatch.setattr(module, "_BAND", band)


@pytest.mark.usefixtures("way_to_count")
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("values", [None, VALUES])
@pytest.mark.parametrize("name", LISTS)
def test_against_listed_paths(directed, weight, values, name):
    sources, targets = LISTS[name]
    for seed in range(2):
        G = nx.gnm_random_graph(12, 24 if directed else 15, seed=seed, directed=directed)
        for u, v in G.edges:
            G[u][v]["weight"] = 1 + (u * v + seed) % 3
        H = (ga.DiGraph if directed else ga.Graph).from_networkx(G, weight=weight)
        options = {"source_values": H.dict_to_vector(values)}
        *nodes, edges = by_listing(G, sources, targets, values, weight=weight)
        for endpoints in (False, True):
            for chunksize in (2, None):
                got = ga.betweenness_centrality(
                    H, sources, targets, endpoints=endpoints, chunksize=chunksize, **options
                )
                np.testing.assert_allclose(got.to_dense(0), nodes[endpoints], atol=1e-12)
        got = ga.edge_betweenness_centrality(H, sources, targets, **options)
        np.testing.assert_allclose(got.to_dense(0), edges, atol=1e-12)


def test_no_search_from_a_source_that_counts_0(monkeypatch):
    searched = []
    forward = betweenness._forward
    monkeypatch.setattr(
        betweenness, "_forward", lambda A, ids, *_: searched.extend(ids) or forward(A, ids, *_)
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


@pytest.mark.parametrize(
    ("kind", "first"),
    [(ga.Graph, None), (ga.DiGraph, None), (ga.Graph, 1), (ga.DiGraph, 1), (ga.DiGraph, 0)],
)
def test_more_paths_than_a_float_can_hold(kind, first):
    """2,000 diamonds in a row, and beside them one more of the 2**2000 + 1 paths to their end.

    `first` is the weight of the edges of the first diamond, None for no weights.
    """
    k = 2000
    i = np.arange(k)
    path = np.r_[0, np.arange(3 * k + 1, 5 * k), 3 * k]
    top, left, right, bottom = 3 * i, 3 * i + 1, 3 * i + 2, 3 * i + 3
    tails = np.r_[top, top, left, right, path[:-1]]
    heads = np.r_[left, right, bottom, bottom, path[1:]]
    weights = None
    if first is not None:
        lengths = 1.0 + i % 2
        lengths[[0, 2]] = first, 2 - first
        weights = np.r_[np.tile(lengths, 4), np.full(2 * k, 1.5)]
    G = kind.from_edges(tails, heads, weights, nodes=np.arange(5 * k))

    # Half of the paths to the bottom of a diamond and on from there are on either side
    half = (3 * (k - 1 - i) + 1) / 2
    along = 2 * k - 1 - np.arange(2 * k)  # the nodes that only the path beside them leads to
    want = np.zeros(len(G))
    want[path[1:-1]] = along[1:]
    want[top] = 2 * half + 2
    want[left] = want[right] = half
    want[0] = 0
    got = ga.betweenness_centrality(G, [0]).to_dense(0)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-200)

    edges = np.r_[half + 1, half + 1, half, half, along]
    want = Matrix.from_coo(tails, heads, edges, nrows=len(G), ncols=len(G))
    if kind is ga.Graph:
        want << binary.plus(want | want.T)
    got = ga.edge_betweenness_centrality(G, [0])
    assert got.isclose(want, rel_tol=1e-12, abs_tol=1e-200)


@pytest.mark.parametrize("func", [ga.betweenness_centrality, ga.edge_betweenness_centrality])
@pytest.mark.parametrize("turned", [False, True])
def test_many_paths_from_a_source_of_large_value(func, turned):
    """Beside 1,700 diamonds, the counts of a level are 2**1700 apart, which is just not too much.

    Then the value must not be divided by the smallest.
    """
    k = 1700
    top = 3 * np.arange(k)
    path = np.r_[0, np.arange(3 * k + 1, 5 * k), 3 * k]
    tails = np.r_[top, top, top + 1, top + 2, path[:-1]]
    heads = np.r_[top + 1, top + 2, top + 3, top + 3, path[1:]]
    G = ga.DiGraph.from_edges(tails, heads, nodes=np.arange(5 * k))
    # With one target it walks from there, and each node that it reaches has a large value
    ends = {"targets": [3 * k]} if turned else {"sources": [0]}
    ones = Vector.from_scalar(1.0, len(G))
    got = func(G, **ends, source_values=binary.times(ones, 1e60).new())
    want = func(G, **ends, source_values=ones)
    assert binary.truediv(got, 1e60).new().isclose(want, rel_tol=1e-12, abs_tol=1e-200)


def test_more_paths_than_a_float_can_hold_through_wide_layers():
    """300 layers of 16 nodes, each joined to all of the next: 16**299 paths lead to the last."""
    width, k = 16, 300
    layers = 1 + np.arange(k * width).reshape(k, width)
    tails = np.r_[np.zeros(width, int), np.repeat(layers[:-1], width, axis=1).ravel()]
    heads = np.r_[layers[0], np.tile(layers[1:], width).ravel()]
    G = ga.Graph.from_edges(tails, heads, nodes=np.arange(k * width + 1))
    want = np.r_[0, np.repeat(np.arange(k)[::-1], width)]
    np.testing.assert_allclose(ga.betweenness_centrality(G, [0]).to_dense(0), want, rtol=1e-12)


def test_more_paths_than_a_float_can_hold_on_a_grid():
    """From a corner, the nodes of each level pass on one path to each node further away."""
    side = 520
    ids = np.arange(side * side).reshape(side, side)
    tails = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
    heads = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
    G = ga.Graph.from_edges(tails, heads, nodes=ids.ravel())
    got = ga.betweenness_centrality(G, [0]).to_dense(0).reshape(side, side)
    np.testing.assert_allclose(got, got.T, rtol=1e-10)
    level = np.add.outer(np.arange(side), np.arange(side)).ravel()
    further = side**2 - np.cumsum(np.bincount(level))
    np.testing.assert_allclose(np.bincount(level, got.ravel())[1:], further[1:], rtol=1e-10)
