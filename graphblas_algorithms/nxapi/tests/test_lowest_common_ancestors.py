"""`lowest_common_ancestor` refuses what NetworkX does: a cyclic or null graph, an absent node."""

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


def test_acyclicity_is_asked_once_per_graph():
    """The answer is cached on the graph; a poisoned entry proves the second call reads it."""
    G = DiGraph.from_networkx(nx.DiGraph([(0, 1), (1, 2)]))
    assert "is_acyclic" not in G._cache
    assert algorithms.is_acyclic(G) is True
    assert G._cache["is_acyclic"] is True
    G._cache["is_acyclic"] = False
    assert algorithms.is_acyclic(G) is False

    cyclic = DiGraph.from_networkx(nx.DiGraph([(0, 1), (1, 0)]))
    assert algorithms.is_acyclic(cyclic) is False
    assert cyclic._cache["is_acyclic"] is False
    cyclic._cache["is_acyclic"] = True
    assert algorithms.is_acyclic(cyclic) is True
