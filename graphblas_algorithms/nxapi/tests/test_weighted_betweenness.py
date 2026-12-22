"""Betweenness and group closeness by weight."""

import itertools
import random

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms.centrality import _betweenness_weighted
from graphblas_algorithms.classes.digraph import to_graph

WEIGHTS = {
    "many ties": lambda rng: rng.randint(1, 3),
    "sums that round": lambda rng: rng.choice([0.1, 0.2, 0.3]),
    "no ties": lambda rng: rng.random() + 0.001,
}
CASES = list(itertools.product([False, True], WEIGHTS, range(4)))


def random_graph(directed, kind, seed):
    """With a self-loop, a node apart, and an edge without a weight, which weighs 1."""
    rng = random.Random(seed)
    G = nx.gnm_random_graph(14, 30, seed=seed, directed=directed)
    G.add_edge(3, 3)
    for *_, data in G.edges(data=True):
        data["cost"] = WEIGHTS[kind](rng)
    del next(iter(G.edges(data=True)))[2]["cost"]
    G.add_node("apart")
    return G


def with_shuffled_ids(G, seed):
    """The same graph, whose ids do not follow the order of its nodes."""
    ids = np.random.default_rng(seed).permutation(len(G))
    old = np.argsort(ids)
    key_to_id = dict(zip(G, ids.tolist(), strict=True))
    return type(G)(G.matrix[old, old].new(), key_to_id=key_to_id, weight=G._weight)


def by_counting(G, sources, targets):
    """The nodes and the edges on each shortest path, each path listed."""
    nodes, edges = dict.fromkeys(G, 0.0), dict.fromkeys(G.edges, 0.0)
    for s, t in itertools.product(sources, targets):
        if s == t or not nx.has_path(G, s, t):
            continue
        paths = list(nx.all_shortest_paths(G, s, t, weight="cost"))
        share = (1 if G.is_directed() else 0.5) / len(paths)
        for path in paths:
            for node in path[1:-1]:
                nodes[node] += share
            for edge in itertools.pairwise(path):
                edges[edge if edge in edges else edge[::-1]] += share
    return nodes, edges


def check(got, want):
    assert dict(got) == pytest.approx(want, rel=1e-10, abs=1e-10)


@pytest.mark.parametrize(("directed", "kind", "seed"), CASES)
def test_against_networkx(directed, kind, seed):
    G = random_graph(directed, kind, seed)
    native = to_graph(G, weight="cost")
    if seed % 2:
        native = with_shuffled_ids(native, seed)
    for name, options in (
        ("betweenness_centrality", {}),
        ("betweenness_centrality", {"k": 5, "seed": 1, "endpoints": True}),
        ("betweenness_centrality", {"normalized": False, "endpoints": True}),
        ("edge_betweenness_centrality", {}),
        ("edge_betweenness_centrality", {"k": 5, "seed": 1, "normalized": False}),
    ):
        want = getattr(nx, name)(G, weight="cost", **options)
        check(getattr(nxapi, name)(native, weight="cost", chunksize=4, **options), want)
    for group in ([0], [0, 5, "apart"]):
        want = nx.group_closeness_centrality(G, group, weight="cost")
        got = nxapi.group_closeness_centrality(native, group, weight="cost")
        assert got == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("most", [1, 2**21])
def test_subsets_against_counted_paths(monkeypatch, directed, most):
    """NetworkX shares an edge's credit wrongly where a node that is no target has ties."""
    monkeypatch.setattr(_betweenness_weighted, "_MOST_EDGES", most)
    for seed in range(4):
        G = random_graph(directed, "many ties", seed)
        native = with_shuffled_ids(to_graph(G, weight="cost"), seed)
        sources, targets = [0, 1, 2, 3, 4, "apart"], [2, 9, 10, 11]
        nodes, edges = by_counting(G, sources, targets)
        args = native, sources, targets
        check(nxapi.betweenness_centrality_subset(*args, weight="cost"), nodes)
        check(nxapi.edge_betweenness_centrality_subset(*args, weight="cost"), edges)


def test_weights_that_are_not_positive():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 3), (1, 2, -1), (0, 2, 2), (2, 3, 0), (4, 5, 0)])
    native = to_graph(G, weight="weight")
    got = nxapi.betweenness_centrality(native, normalized=False, weight="weight")
    assert dict(got) == {0: 0, 1: 1, 2: 2, 3: 0, 4: 0, 5: 0}
    G.add_edge(2, 1, weight=-1)
    with pytest.raises(nx.NetworkXUnbounded):
        nxapi.betweenness_centrality(to_graph(G, weight="weight"), weight="weight")


@pytest.mark.parametrize("weight", [0.0, 1e-20])
def test_refuses_paths_it_cannot_count(weight):
    """1 + 1e-20 is 1, so a path could go back and forth along that edge."""
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, weight), (2, 3, 1.0)])
    with pytest.raises(NotImplementedError, match="must be above 0"):
        nxapi.betweenness_centrality(to_graph(G, weight="weight"), weight="weight")


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("others", [[1], [1, 2.5]])
@pytest.mark.parametrize("unusable", [float("inf"), float("nan")])
def test_an_edge_of_inf_or_nan_is_not_used(directed, others, unusable):
    G = random_graph(directed, "no ties", 0)
    weights = [unusable, *others]
    for i, (*_, data) in enumerate(G.edges(data=True)):
        data["cost"] = weights[i % len(weights)]
    without = G.edge_subgraph([e for e in G.edges if np.isfinite(G.edges[e]["cost"])]).copy()
    native = to_graph(G, weight="cost")
    nodes = nx.betweenness_centrality(without, weight="cost", normalized=False)
    got = nxapi.betweenness_centrality(native, weight="cost", normalized=False)
    check(got, dict.fromkeys(G, 0.0) | nodes)
    edges = nx.edge_betweenness_centrality(without, weight="cost", normalized=False)
    edges = {e if e in set(G.edges) else e[::-1]: v for e, v in edges.items()}
    got = nxapi.edge_betweenness_centrality(native, weight="cost", normalized=False)
    check(got, dict.fromkeys(G.edges, 0.0) | edges)


@pytest.mark.parametrize("weight", [None, "cost"])
def test_an_edge_is_named_as_in_the_graph(weight):
    """From its end first in node order, whichever has the lower id."""
    G = to_graph(random_graph(False, "many ties", 0), weight="cost")
    G = with_shuffled_ids(G, 0)
    args = G, [0, 1, 2], [7, 8, 9]
    for scores in (
        nxapi.edge_betweenness_centrality(G, weight=weight),
        nxapi.edge_betweenness_centrality_subset(*args, weight=weight),
    ):
        assert scores.keys() == set(G.edges)
