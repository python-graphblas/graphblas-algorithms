"""all_pairs_dijkstra_path_length: NetworkX's targets and lengths for each source, or a decline.

Lengths are compared exactly where they are integers and within rounding where they are
floats. Each dict's order is the backend's own: the source, then by increasing length.
"""

import math
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import DiGraph, Graph, nxapi
from graphblas_algorithms.algorithms.shortest_paths import weighted
from graphblas_algorithms.interface import Dispatcher

NAME = "all_pairs_dijkstra_path_length"


def in_node_order(edges, n, directed=False):
    """A graph over nodes 0..n-1 whose successors follow node order."""
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(n))
    key = (lambda e: e[:2]) if directed else (lambda e: (min(e[:2]), max(e[:2])))
    for u, v, w in sorted(edges, key=key):
        if w is None:
            G.add_edge(u, v)
        else:
            G.add_edge(u, v, weight=w)
    return G


def near(want, rel=1e-12):
    """`want`, a source's lengths, exactly where they are integers, else within `rel`."""
    if all(type(x) is int for x in want.values()):
        return want
    return pytest.approx(want, rel=rel)


def assert_shortest(G, source, lengths, rel):
    """No edge shortens a length, and each but the source's is a path's: an edge in is tight."""
    pred = G.pred if G.is_directed() else G.adj
    for u, du in lengths.items():
        for v, data in G.adj[u].items():
            assert lengths[v] <= du + data.get("weight", 1) or math.isclose(
                lengths[v], du + data.get("weight", 1), rel_tol=rel
            )
    for v, dv in lengths.items():
        if v != source:
            assert any(
                u in lengths and math.isclose(lengths[u] + data.get("weight", 1), dv, rel_tol=rel)
                for u, data in pred[v].items()
            ), (source, v)


def assert_as_networkx(G, rel=1e-12, **kwargs):
    want = dict(nx.all_pairs_dijkstra_path_length(G, **kwargs))
    got = list(nx.all_pairs_dijkstra_path_length(G, backend="graphblas", **kwargs))
    assert dict(got).keys() == want.keys()
    for source, lengths in got:
        assert lengths == near(want[source], rel)
        # The source first, at the integer 0, and then by increasing length.
        values = list(lengths.values())
        assert next(iter(lengths)) == source
        assert type(values[0]) is int
        assert values[0] == 0
        assert all(a <= b for a, b in pairwise(values))
        if kwargs.get("cutoff") is None:
            assert_shortest(G, source, lengths, rel)


GRID = [(u, v, 1) for u, v in nx.convert_node_labels_to_integers(nx.grid_2d_graph(4, 4)).edges]
TREE = [(u, v, 1) for u, v in nx.balanced_tree(2, 3).edges]
GRAPHS = {
    "ties": ([(0, 5, 1), (0, 3, 2), (5, 1, 1), (3, 2, 1)], 6, False),
    "unit grid": (GRID, 16, False),
    "unweighted grid": ([(u, v, None) for u, v, _ in GRID], 16, False),
    "integer grid": ([(u, v, 1 + (u * v) % 3) for u, v, _ in GRID], 16, False),
    "tenths grid": ([(u, v, (0.1, 0.2, 0.3)[(u + v) % 3]) for u, v, _ in GRID], 16, False),
    "zero weights": ([(u, v, (u + v) % 2) for u, v, _ in GRID], 16, False),
    "unit tree": (TREE, 15, False),
    "directed integers": (
        [(u, (u * 7 + k) % 12, k) for u in range(12) for k in (1, 2, 3)],
        12,
        True,
    ),
    "inf weights": ([(0, 1, math.inf), (1, 2, 1.0), (0, 3, 1.0), (3, 2, math.inf)], 5, False),
    "a self-loop": ([(0, 0, 1), (0, 1, 1), (1, 2, 1), (0, 2, 2)], 3, False),
    "a longer edge from earlier": (
        [(0, 1, 1), (0, 2, 2), (1, 4, 5), (2, 3, 1), (2, 4, 1)],
        5,
        False,
    ),
    "a longer directed edge from earlier": (
        [(0, 1, 1), (0, 2, 2), (1, 4, 5), (2, 3, 1), (2, 4, 1)],
        5,
        True,
    ),
    # From 4, 0 is also at length 0: the source still comes first.
    "a zero weight out of a source": ([(4, 0, 0), (0, 1, 1), (1, 2, 1), (4, 3, 2)], 5, True),
    "edgeless": ([], 3, False),
}


@pytest.mark.parametrize("graph", sorted(GRAPHS))
@pytest.mark.parametrize("cutoff", [None, 0, 1, 2, 2.5, -1, math.nan, math.inf])
def test_every_length_as_networkx(graph, cutoff):
    edges, n, directed = GRAPHS[graph]
    assert_as_networkx(in_node_order(edges, n, directed), cutoff=cutoff)


NEGATIVE_OR_NAN = {
    "negative, unseen": [(0, 1, 1), (1, 2, -1), (0, 2, 3)],
    "negative, contradictory": [(0, 1, 2), (1, 2, -3), (0, 2, 1), (2, 3, 1)],
    "negative self-loop": [(0, 0, -1), (0, 1, 1)],
    "-inf": [(0, 1, 1.0), (1, 2, -math.inf)],
    "nan": [(0, 1, 1.0), (1, 2, math.nan), (0, 2, 3.0), (2, 3, 1.0)],
    "nan self-loop": [(0, 0, math.nan), (0, 1, 1.0)],
}


def items(f):
    """Every item, or the items before an exception and its type and args."""
    seen = []
    try:
        for s, d in f():
            seen.append((s, list(d.items())))
    except Exception as exc:
        return seen, type(exc), exc.args
    return seen, None, None


@pytest.mark.parametrize("graph", sorted(NEGATIVE_OR_NAN))
@pytest.mark.parametrize("directed", [False, True])
def test_negative_and_nan_weights_are_left_to_networkx(graph, directed):
    """NetworkX's answer, ValueError included, follows its walk; it answers them itself."""
    G = in_node_order(NEGATIVE_OR_NAN[graph], 4, directed)
    with pytest.raises(NotImplementedError) as info:
        nx.all_pairs_dijkstra_path_length(G, backend="graphblas")
    assert "negative or NaN" in f"{info.value} {info.value.__cause__}"
    want = items(lambda: nx.all_pairs_dijkstra_path_length(G, backend="networkx"))
    with nx.config(backend_priority=["graphblas"], warnings_to_ignore={"cache"}):
        got = items(lambda: nx.all_pairs_dijkstra_path_length(G))
    assert repr(got) == repr(want)


@pytest.mark.parametrize("cutoff", [None, 0.65, np.float64(0.65)])
def test_float32_weights_are_served(cutoff):
    """Added in float32 as NetworkX adds them, though not in its order."""
    edges = [(u, v, np.float32(w)) for u, v, w in GRAPHS["tenths grid"][0]]
    assert_as_networkx(in_node_order(edges, 16), rel=1e-6, cutoff=cutoff)


def test_a_backend_graph_is_answered():
    for edges, n, directed in [GRAPHS["ties"], GRAPHS["directed integers"]]:
        H = in_node_order(edges, n, directed)
        G = (DiGraph if directed else Graph).from_networkx(H, weight="weight")
        want = dict(nx.all_pairs_dijkstra_path_length(H))
        assert dict(nx.all_pairs_dijkstra_path_length(G)) == want


def test_string_nodes_are_answered_with_their_keys():
    G = nx.relabel_nodes(in_node_order(GRAPHS["unit grid"][0], 16), {i: f"n{i}" for i in range(16)})
    assert_as_networkx(G)


@pytest.mark.parametrize("entries", [1, 40, 50])
def test_small_batches_give_the_same_lengths(monkeypatch, entries):
    monkeypatch.setattr(weighted, "_BATCH_ENTRIES", entries)
    for graph in ["unit grid", "integer grid", "zero weights", "directed integers"]:
        edges, n, directed = GRAPHS[graph]
        assert_as_networkx(in_node_order(edges, n, directed))


def edges_after_nodes(edges, directed=False):
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(3))
    G.add_edges_from(edges, weight=1)
    return G


# Graphs whose successors do not follow node order.
OUT_OF_ORDER = {
    "undirected": lambda: edges_after_nodes([(0, 2), (0, 1)]),
    "directed": lambda: edges_after_nodes([(0, 2), (0, 1)], directed=True),
    "cycle_graph": lambda: nx.cycle_graph(9),
    "grid_2d_graph": lambda: nx.grid_2d_graph(4, 3),
    "karate_club_graph": nx.karate_club_graph,
    "gnm_random_graph": lambda: nx.gnm_random_graph(30, 60, seed=1),
    "directed gnm_random_graph": lambda: nx.gnm_random_graph(30, 90, seed=1, directed=True),
    "hypercube_graph": lambda: nx.hypercube_graph(3),
}


@pytest.mark.parametrize("graph", sorted(OUT_OF_ORDER))
@pytest.mark.parametrize("weights", [None, (1, 2, 3), (0, 1, 2), (0.1, 0.2, 0.3)])
def test_graphs_built_from_edges(graph, weights):
    G = OUT_OF_ORDER[graph]()
    if weights is not None:
        for i, (_u, _v, data) in enumerate(G.edges(data=True)):
            data["weight"] = weights[i % len(weights)]
    assert_as_networkx(G)


def test_integer_sums_that_could_overflow_raise_when_called():
    """Not at the first item, which is read after NetworkX's dispatcher has returned."""
    G = nx.path_graph(4)
    nx.set_edge_attributes(G, 2**61, "weight")
    with pytest.raises(OverflowError):
        nxapi.all_pairs_dijkstra_path_length(G)


def test_a_graph_reporting_another_adjacency_is_declined():
    class Reported(nx.Graph):
        def adjacency(self):
            return iter([])

    G = Reported(nx.path_graph(4))
    assert isinstance(Dispatcher.can_run(NAME, (G,), {}), str)


@pytest.mark.parametrize(
    "cutoff",
    [Decimal(1), Fraction(1, 3), np.float32(0.5), 2**53, -(2**60), np.int64(2**60), "1"],
)
def test_a_cutoff_that_compares_unlike_a_matrix_is_declined(cutoff):
    G = in_node_order(GRAPHS["unit grid"][0], 16)
    assert isinstance(Dispatcher.can_run(NAME, (G,), {"cutoff": cutoff}), str)


@pytest.mark.parametrize("cutoff", [None, 1, 2.5, True, np.int64(3), np.float64(2.5), math.inf])
def test_a_plain_cutoff_is_served(cutoff):
    G = in_node_order(GRAPHS["unit grid"][0], 16)
    assert Dispatcher.can_run(NAME, (G,), {"cutoff": cutoff}) is True
    assert_as_networkx(G, cutoff=cutoff)


def test_a_weight_function_is_declined():
    G = in_node_order(GRAPHS["unit grid"][0], 16)
    assert isinstance(Dispatcher.can_run(NAME, (G,), {"weight": lambda u, v, d: 1}), str)


@pytest.mark.parametrize("weights", ["int", "float", "inf self-loops"])
@pytest.mark.parametrize(
    "cutoff",
    [
        -math.inf,
        -1,
        -0.5,
        0,
        2.5,
        2**53 + 1,
        2**53 + 3,
        2**62,
        2**63,
        2**70,
        1e300,
        math.inf,
        math.nan,
    ],
)
def test_any_cutoff_keeps_what_networkx_keeps(weights, cutoff):
    """Directly, past what `can_run` serves: an integer cutoff with float lengths, and back."""
    if weights == "inf self-loops":
        # No edge joins two nodes, so each length is a source's 0, which inf does not bound.
        H = in_node_order([(0, 0, math.inf), (2, 2, math.inf)], 3, directed=True)
    else:
        big = 2**52 if weights == "int" else 2.0**52
        one = 1 if weights == "int" else 1.0
        # Lengths 2**53 + 1, which a float does not hold, and 2**53 + 4, past 2**53 + 3.
        H = in_node_order([(0, 1, big), (1, 2, big), (2, 3, one), (2, 5, 4 * one), (0, 4, 2)], 6)
    G = (DiGraph if H.is_directed() else Graph).from_networkx(H, weight="weight")
    want = dict(nx.all_pairs_dijkstra_path_length(H, cutoff=cutoff))
    got = {
        s: dict(zip(ids, lengths, strict=True))
        for s, ids, lengths in weighted.dijkstra_path_lengths(G, cutoff=cutoff)
    }
    assert got.keys() == want.keys()
    assert all(got[s] == near(want[s]) for s in want)
