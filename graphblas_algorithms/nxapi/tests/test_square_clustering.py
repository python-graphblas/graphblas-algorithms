"""square_clustering and k_truss on self-loops, which no square or truss uses, and weights."""

from collections.abc import Mapping

import networkx as nx
import pytest

from graphblas_algorithms import DiGraph, Graph, nxapi
from graphblas_algorithms.nxapi.exception import NetworkXNotImplemented
from graphblas_algorithms.tests._approx import approx


def native(G):
    return (DiGraph if G.is_directed() else Graph).from_networkx(G)


def _plus_isolated(G, node):
    G.add_node(node)
    return G


def _plus_self_loops(G):
    G.add_edges_from((v, v) for v in list(G)[::2])
    return G


CASES = {
    "self loop": lambda: nx.Graph([(0, 0), (0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]),
    "two self loops": lambda: nx.Graph([(0, 0), (1, 1), (0, 1)]),
    "networkx's own": lambda: nx.Graph([(1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (4, 5)]),
    "complete": lambda: nx.complete_graph(4),
    "path": lambda: nx.path_graph(5),
    "degree one": lambda: nx.Graph([(0, 1)]),
    "single node": lambda: nx.empty_graph(1),
    "isolated node": lambda: _plus_isolated(nx.Graph([(0, 1), (1, 2), (2, 0)]), 9),
    "directed": lambda: nx.gnp_random_graph(12, 0.4, seed=1, directed=True),
    "directed, self loops": lambda: _plus_self_loops(
        nx.gnp_random_graph(12, 0.3, seed=2, directed=True)
    ),
    # 0 and 9 share successors, and 9 is reached from 0 in the second graph only
    "directed, opposite corner out of reach": lambda: nx.DiGraph(
        [(0, 1), (0, 2), (9, 1), (9, 2), (1, 3), (2, 3), (1, 4), (2, 4)]
    ),
    "directed, opposite corner two steps away": lambda: nx.DiGraph(
        [(0, 1), (0, 2), (9, 1), (9, 2), (1, 3), (2, 3), (1, 4), (2, 4), (1, 9)]
    ),
    # There are more squares here than the formula counts as possible, so NetworkX gives 0
    "directed, dead ends": lambda: nx.DiGraph([(0, 1), (0, 2), (1, 3), (3, 1), (3, 2)]),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_square_clustering_matches_networkx(case):
    G = CASES[case]()
    assert dict(nxapi.square_clustering(native(G))) == approx(nx.square_clustering(G))


@pytest.mark.parametrize("case", sorted(CASES))
def test_square_clustering_subset_matches_networkx(case):
    """A requested node with no squares is 0, not absent."""
    G = CASES[case]()
    for node in G:
        got = nxapi.square_clustering(native(G), [node])
        assert dict(got) == approx(nx.square_clustering(G, [node]))
        assert set(dict(got)) == {node}


@pytest.mark.parametrize("case", sorted(CASES))
def test_square_clustering_single_node_matches_networkx(case):
    G = CASES[case]()
    for node in G:
        got = nxapi.square_clustering(native(G), node)
        assert not isinstance(got, Mapping)
        assert got == pytest.approx(nx.square_clustering(G, node))


def test_square_clustering_reads_no_edge_values():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 2), (0, 2, 3), (2, 3, 1), (1, 3, 9), (3, 4, 0.5)])
    GB = Graph.from_networkx(G, weight="weight")
    assert dict(nxapi.square_clustering(GB)) == approx(nx.square_clustering(G))
    assert dict(nxapi.square_clustering(GB, [0, 1])) == approx(nx.square_clustering(G, [0, 1]))
    assert nxapi.square_clustering(GB, 1) == pytest.approx(nx.square_clustering(G, 1))


def test_k_truss_refuses_self_loops():
    G = nx.Graph([(0, 0), (0, 1), (1, 2), (2, 0)])
    with pytest.raises(NetworkXNotImplemented, match="self loops"):
        nxapi.k_truss(native(G), 3)


@pytest.mark.parametrize("case", ["networkx's own", "complete", "path", "single node"])
def test_k_truss_matches_networkx_without_self_loops(case):
    G = CASES[case]()
    want = nx.k_truss(G, 3)
    got = nxapi.k_truss(native(G), 3).to_networkx()
    assert sorted(got.nodes()) == sorted(want.nodes())
    assert sorted(map(sorted, got.edges())) == sorted(map(sorted, want.edges()))
