"""Negative cycles and unreachable pairs in the floyd_warshall family, against NetworkX."""

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import DiGraph, Graph, nxapi
from graphblas_algorithms.nxapi.exception import NetworkXUnbounded

FLOYD = ["floyd_warshall", "floyd_warshall_predecessor_and_distance", "floyd_warshall_numpy"]


def convert(G):
    # Every name here is dispatchable with `edge_attrs="weight"`, so this is the graph the
    # dispatcher would build.
    return (DiGraph if G.is_directed() else Graph).from_networkx(G, weight="weight")


def nx_detects_negative_cycles():
    """Whether the installed NetworkX raises for a negative cycle (3.7 and later)."""
    G = nx.DiGraph([(0, 1, {"weight": -1}), (1, 0, {"weight": -1})])
    try:
        nx.floyd_warshall_numpy(G)
    except nx.NetworkXUnbounded:
        return True
    return False


NX_DETECTS_NEGATIVE_CYCLES = nx_detects_negative_cycles()


def negative():
    """Graphs whose shortest paths are undefined, and why each one is a cycle."""
    return {
        # Around the cycle: 1 - 7 + 1 + 1 + 1 = -3.
        "directed cycle": nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": -7}),
                (2, 3, {"weight": 1}),
                (3, 4, {"weight": 1}),
                (4, 0, {"weight": 1}),
            ]
        ),
        # A cycle of one node, which an off-diagonal distance matrix cannot see.
        "self-loop": nx.DiGraph([(0, 0, {"weight": -1}), (0, 1, {"weight": 1})]),
        # Undirected, so the single edge is a two-node cycle costing -2.
        "undirected edge": nx.Graph([(0, 1, {"weight": -1}), (1, 2, {"weight": 1})]),
    }


def bounded():
    """Negative weights, but no negative closed walk, so these must all succeed."""
    return {
        # Around the cycle: 1 - 4 + 1 + 1 + 1 = 0. Zero is not negative.
        "zero cycle": nx.DiGraph(
            [
                (0, 1, {"weight": 1}),
                (1, 2, {"weight": -4}),
                (2, 3, {"weight": 1}),
                (3, 4, {"weight": 1}),
                (4, 0, {"weight": 1}),
            ]
        ),
        "zero self-loop": nx.DiGraph([(0, 0, {"weight": 0}), (0, 1, {"weight": 1})]),
        "acyclic negative edge": nx.DiGraph([(0, 1, {"weight": -5}), (1, 2, {"weight": 1})]),
        "unweighted cycle": nx.DiGraph([(0, 1), (1, 2), (2, 0)]),
        "disconnected": nx.Graph([(0, 1), (2, 3)]),
        "single node": nx.empty_graph(1),
    }


@pytest.mark.parametrize("name", FLOYD)
@pytest.mark.parametrize("case", sorted(negative()))
def test_negative_cycle_raises(name, case):
    """We raise on every NetworkX; NetworkX itself does from 3.7 on."""
    G = negative()[case]
    if NX_DETECTS_NEGATIVE_CYCLES:
        with pytest.raises(nx.NetworkXUnbounded, match="Negative cycle detected"):
            getattr(nx, name)(G)
    with pytest.raises(NetworkXUnbounded, match="Negative cycle detected"):
        getattr(nxapi, name)(convert(G))


def distances(result):
    """The distances one of the FLOYD names returned, as `{pair: value}`.

    Predecessors are left out: two equally short paths are a tie either side may break.
    """
    if isinstance(result, tuple):
        result = result[1]
    if isinstance(result, np.ndarray):
        return {(i, j): v for i, row in enumerate(result.tolist()) for j, v in enumerate(row)}
    return {(u, v): d for u, row in dict(result).items() for v, d in dict(row).items()}


@pytest.mark.parametrize("name", FLOYD)
@pytest.mark.parametrize("case", sorted(bounded()))
def test_bounded_graphs_are_answered_as_networkx_does(name, case):
    """Answered, with NetworkX's distances.

    A guard that refused, or one that returned the unrelaxed weights, would not raise either.
    """
    G = bounded()[case]
    want = getattr(nx, name)(G)
    got = getattr(nxapi, name)(convert(G))
    assert distances(got) == pytest.approx(distances(want))


@pytest.mark.parametrize("case", ["disconnected", "single node", "path", "isolated node"])
def test_floyd_warshall_has_every_pair(case):
    """NetworkX's result reads `inf` for an unreachable pair."""
    G = {
        "disconnected": nx.Graph([(0, 1), (2, 3)]),
        "single node": nx.empty_graph(1),
        "path": nx.path_graph(3),
        "isolated node": nx.Graph([(0, 1)]),
    }[case]
    if case == "isolated node":
        G.add_node(9)
    want = {k: dict(v) for k, v in nx.floyd_warshall(G).items()}
    got = {k: dict(v) for k, v in nxapi.floyd_warshall(convert(G)).items()}
    assert got == want
    for row in got.values():
        assert set(row) == set(G)


@pytest.mark.parametrize("name", ["floyd_warshall", "floyd_warshall_predecessor_and_distance"])
def test_an_edgeless_graph_has_integer_distances(name):
    """NetworkX writes an integer zero on the diagonal."""
    G = nx.empty_graph(2)
    want = distances(getattr(nx, name)(G))
    got = distances(getattr(nxapi, name)(convert(G)))
    assert {k: (v, type(v)) for k, v in got.items()} == {k: (v, type(v)) for k, v in want.items()}


def undirected_shapes():
    return {
        "path": nx.path_graph(6),
        "cycle": nx.cycle_graph(5),
        "star": nx.star_graph(3),
        "tree": nx.balanced_tree(2, 3),
        "bridge": nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (2, 10), (10, 11)]),
        "weighted": nx.Graph(
            [(0, 1, {"weight": 2.0}), (1, 2, {"weight": 1.0}), (0, 2, {"weight": 5.0})]
        ),
        "disconnected": nx.Graph([(0, 1), (2, 3)]),
        "self-loops": nx.Graph([(0, 0), (0, 1), (1, 2), (5, 5)]),
    }


@pytest.mark.parametrize("case", sorted(undirected_shapes()))
def test_undirected_predecessors_match_networkx(case):
    """The node before v on the way from u is not the node before u on the way from v."""
    G = undirected_shapes()[case]
    want = nx.floyd_warshall_predecessor_and_distance(G)[0]
    got = nxapi.floyd_warshall_predecessor_and_distance(convert(G))[0]
    assert {u: dict(row) for u, row in dict(got).items()} == {
        u: dict(row) for u, row in dict(want).items()
    }


def test_a_self_loop_is_its_own_predecessor_in_a_digraph():
    G = nx.DiGraph([(0, 0), (0, 1), (1, 1), (5, 5)])
    want = nx.floyd_warshall_predecessor_and_distance(G)[0]
    got = nxapi.floyd_warshall_predecessor_and_distance(convert(G))[0]
    assert {u: dict(row) for u, row in dict(got).items()} == {
        u: dict(row) for u, row in dict(want).items()
    }


@pytest.mark.parametrize("case", sorted(undirected_shapes()))
def test_reconstruct_path_from_our_predecessors(case):
    """NetworkX's `reconstruct_path` walks our map to the same paths, and terminates."""
    G = undirected_shapes()[case]
    ours = nxapi.floyd_warshall_predecessor_and_distance(convert(G))[0]
    theirs = nx.floyd_warshall_predecessor_and_distance(G)[0]

    def walk(pred, u, v):
        # NetworkX's helper raises for an unreachable pair; compare that too.
        try:
            return nx.reconstruct_path(u, v, pred)
        except KeyError as e:
            return f"KeyError({e})"

    for u in G:
        for v in G:
            if u != v:
                assert walk(ours, u, v) == walk(theirs, u, v)
