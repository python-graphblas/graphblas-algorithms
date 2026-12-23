"""The functions refuse what NetworkX does: a cyclic or null graph, an absent node."""

import random
from importlib import import_module

import networkx as nx
import pytest

from graphblas_algorithms import DiGraph, algorithms, nxapi
from graphblas_algorithms.nxapi.exception import (
    NetworkXError,
    NetworkXPointlessConcept,
    NodeNotFound,
)


@pytest.mark.parametrize(
    "edges",
    [
        [],
        [(0, 1)],
        [(0, 1), (1, 2), (2, 3)],
        [(0, 1), (0, 2), (1, 3), (2, 3)],
        [(0, 1), (2, 3), (3, 2)],
        [(0, 1), (1, 2), (2, 0)],
        [(0, 0), (0, 1)],
        [(0, 1), (1, 2), (2, 1)],
    ],
    ids=[
        "empty",
        "single edge",
        "path",
        "diamond",
        "two components, one cyclic",
        "cycle",
        "self-loop",
        "cycle with a tail",
    ],
)
def test_is_acyclic(edges):
    G = nx.DiGraph(edges)
    assert algorithms.is_acyclic(DiGraph.from_networkx(G)) is nx.is_directed_acyclic_graph(G)


def test_lowest_common_ancestor_null_graph():
    with pytest.raises(nx.NetworkXPointlessConcept, match="LCA meaningless on null graphs"):
        nx.lowest_common_ancestor(nx.DiGraph(), 1, 2)
    with pytest.raises(NetworkXPointlessConcept, match="LCA meaningless on null graphs"):
        nxapi.lowest_common_ancestor(DiGraph.from_networkx(nx.DiGraph()), 1, 2)


@pytest.mark.parametrize(
    ("case", "edges"),
    [("cycle", [(0, 1), (1, 0)]), ("self-loop", [(0, 0), (0, 1)])],
)
def test_lowest_common_ancestor_needs_a_dag(case, edges):
    G = nx.DiGraph(edges)
    with pytest.raises(nx.NetworkXError, match="only defined on directed acyclic graphs"):
        nx.lowest_common_ancestor(G, 0, 1)
    with pytest.raises(NetworkXError, match="only defined on directed acyclic graphs"):
        nxapi.lowest_common_ancestor(DiGraph.from_networkx(G), 0, 1)


def test_lowest_common_ancestor_on_a_dag_still_works():
    G = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3)])
    assert nxapi.lowest_common_ancestor(DiGraph.from_networkx(G), 1, 2) == (
        nx.lowest_common_ancestor(G, 1, 2)
    )
    assert nxapi.lowest_common_ancestor(DiGraph.from_networkx(G), 3, 3) == (
        nx.lowest_common_ancestor(G, 3, 3)
    )


def test_the_library_answers_beside_a_cycle_and_raises_on_one():
    G = DiGraph.from_networkx(nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 3), (2, 4)]))
    assert algorithms.lowest_common_ancestor(G, 3, 4) == 2
    with pytest.raises(algorithms.exceptions.Unbounded, match="has a cycle"):
        algorithms.lowest_common_ancestor(G, 0, 1)


@pytest.mark.parametrize(("case", "pair"), [("one missing", (0, 99)), ("both missing", (98, 99))])
def test_missing_node_raises_node_not_found(case, pair):
    G = nx.DiGraph([(0, 1), (0, 2)])
    with pytest.raises(nx.NodeNotFound, match="not in G"):
        nx.lowest_common_ancestor(G, *pair)
    with pytest.raises(NodeNotFound, match="not in G"):
        nxapi.lowest_common_ancestor(DiGraph.from_networkx(G), *pair)


def test_null_graph_is_reported_before_missing_nodes():
    """Every node is missing from the empty graph; NetworkX reports the graph."""
    with pytest.raises(NetworkXPointlessConcept):
        nxapi.lowest_common_ancestor(DiGraph.from_networkx(nx.DiGraph()), 98, 99)


def random_dag(rng, n, most_parents):
    names = rng.sample("abcdefghijklmnopqrstuvwxyz", n)
    G = nx.DiGraph()
    G.add_nodes_from(rng.sample(names, n))
    for i in range(1, n):
        G.add_edges_from(
            (rng.choice(names[:i]), names[i]) for _ in range(rng.randint(0, most_parents))
        )
    return G


def is_lowest(G, pair, node):
    common = set.intersection(*(nx.ancestors(G, v) | {v} for v in pair))
    return node in common and not nx.descendants(G, node) & common


@pytest.mark.parametrize("most_parents", [1, 3])
def test_all_pairs(most_parents, monkeypatch):
    module = import_module("graphblas_algorithms.algorithms.lowest_common_ancestors")
    monkeypatch.setattr(module, "_BATCH", 40)  # a few rows at a time
    rng = random.Random(1)
    for n in [1, 2, *range(3, 16)]:
        G = random_dag(rng, n, most_parents)
        some = [(rng.choice(list(G)), rng.choice(list(G))) for _ in range(20)]
        for pairs in [None, some, some[:0]]:
            want = dict(nx.all_pairs_lowest_common_ancestor(G, pairs, backend="networkx"))
            got = list(nx.all_pairs_lowest_common_ancestor(G, pairs, backend="graphblas"))
            assert len(got) == len(want)
            assert dict(got).keys() == want.keys()
            assert all(is_lowest(G, *item) for item in got)


def test_tree_all_pairs():
    rng = random.Random(1)
    for n in range(1, 16):
        G = random_dag(rng, n, 1)
        root = rng.choice(list(G))
        some = [(rng.choice(list(G)), rng.choice(list(G))) for _ in range(20)]
        for pairs in [None, some, some[:0]]:
            want, got = (
                {
                    pair if pairs else frozenset(pair): node
                    for pair, node in nx.tree_all_pairs_lowest_common_ancestor(
                        G, root, pairs, backend=backend
                    )
                }
                for backend in ["networkx", "graphblas"]
            )
            assert got == want


def test_a_tree_in_a_graph_that_is_not_one():
    G = nx.DiGraph([("r", "a"), ("r", "b"), ("b", "c"), ("x", "c"), ("x", "y")])
    got = {frozenset(p): node for p, node in nxapi.tree_all_pairs_lowest_common_ancestor(G, "r")}
    assert len(got) == 10  # and none with x or y
    assert all(is_lowest(G, *item) for item in got.items())  # NetworkX takes x for c's parent
    G.add_edge("a", "c")
    for root in ["r", None]:
        with pytest.raises(NetworkXError):
            list(nxapi.tree_all_pairs_lowest_common_ancestor(G, root))


@pytest.mark.parametrize(
    ("edges", "message"),
    [
        ([(0, 1), (2, 3)], "multiple sources"),
        ([(0, 1), (1, 0)], "contains a cycle"),
        ([(0, 1), (0, 2), (1, 2)], "only defined on trees"),
        ([(0, 1), (2, 3), (3, 2), (2, 4), (4, 2)], "only defined on trees"),  # beside a tree
    ],
)
def test_not_a_tree(edges, message):
    G = nx.DiGraph(edges)
    for backend in ["networkx", "graphblas"]:
        with pytest.raises(nx.NetworkXError, match=message):
            list(nx.tree_all_pairs_lowest_common_ancestor(G, backend=backend))


def test_all_pairs_raises_at_once_and_the_tree_version_when_read():
    G = nx.DiGraph([(0, 1), (1, 0)])
    with pytest.raises(NetworkXError, match="acyclic"):
        nxapi.all_pairs_lowest_common_ancestor(G)
    with pytest.raises(NodeNotFound, match="9"):
        nxapi.all_pairs_lowest_common_ancestor(nx.DiGraph([(0, 1)]), [(0, 9)])
    with pytest.raises(NetworkXPointlessConcept):
        nxapi.all_pairs_lowest_common_ancestor(nx.DiGraph())
    for args, error in [((), NetworkXError), ((9,), NetworkXError), ((0, [(0, 9)]), NodeNotFound)]:
        lazy = nxapi.tree_all_pairs_lowest_common_ancestor(G, *args)
        with pytest.raises(error):
            next(lazy)
    for backend in ["networkx", "graphblas"]:
        pairs = nx.tree_all_pairs_lowest_common_ancestor(
            nx.path_graph(2, nx.DiGraph), 9, backend=backend
        )
        with pytest.raises(nx.NetworkXError, match="The node 9 is not in the digraph"):
            next(pairs)
