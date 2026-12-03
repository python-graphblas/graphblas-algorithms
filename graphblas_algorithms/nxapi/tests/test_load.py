"""load_centrality (newman_betweenness_centrality) and edge_load_centrality against NetworkX.

Keys are compared exactly and values within a relative 1e-12. Each value is a sum of positive
terms, which NetworkX adds source by source and node by node in its walk's order and this
backend in a batch's; NetworkX also adds 1 to each share a node passes up and takes it off at
the end, which rounds a small share. On these graphs the largest relative difference is 4e-16;
on a 70 by 70 grid, 3e-13. A zero is compared exactly.
"""

import math
from decimal import Decimal
from fractions import Fraction
from functools import partial

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import DiGraph, Graph, algorithms
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NODE = "newman_betweenness_centrality"
EDGE_NAME = "edge_load_centrality"
LOAD = nx.load_centrality
EDGE = nx.edge_load_centrality
REL = 1e-12


def outcome(f):
    """What `f()` gives: its value, or its exception's type and args."""
    try:
        return ("value", f())
    except Exception as exc:
        return ("raises", type(exc), exc.args)


def assert_close(got, want):
    """`want`'s keys exactly and its values within REL; a single node's load is a float."""
    if isinstance(want, dict):
        got = dict(got)
        assert got.keys() == want.keys()
        assert got == pytest.approx(want, rel=REL, abs=0)
    else:
        assert type(got) is float
        assert got == pytest.approx(want, rel=REL, abs=0)


# Every edge weighs one value, or no edge has the attribute: what is served weighted.
WEIGHTS = [None, None, "ints", "floats", "float32", "missing"]
VALUES = {"ints": 3, "floats": 0.7, "float32": np.float32(0.3)}
CUTOFFS = [None, None, 0, 1, 2, 2.5, 3, -1, 0.5, math.nan, math.inf, False, True, 10**30]


def random_graph(seed):
    """A small graph, directed or not, often in pieces, with self-loops, some with str labels."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(22))
    G = nx.DiGraph() if rng.random() < 0.5 else nx.Graph()
    G.add_nodes_from(rng.permutation(n).tolist())
    kind = WEIGHTS[seed % len(WEIGHTS)]
    value = VALUES.get(kind)
    for _ in range(int(rng.integers(3 * n + 1))):
        u, v = rng.integers(n, size=2).tolist()
        if value is None:
            G.add_edge(u, v)
        else:
            G.add_edge(u, v, weight=value)
    if seed % 3 == 0:
        G = nx.relabel_nodes(G, {i: f"n{i}" for i in range(n)})
    return G, None if kind is None else "weight", rng


@pytest.mark.parametrize("seed", range(330))
def test_random_graphs_as_networkx(seed):
    G, weight, rng = random_graph(seed)
    cutoff = CUTOFFS[int(rng.integers(len(CUTOFFS)))]
    kwargs = {"cutoff": cutoff, "normalized": bool(rng.integers(2)), "weight": weight}
    assert_close(LOAD(G, backend="graphblas", **kwargs), LOAD(G, **kwargs))
    nodes = list(G)
    some = [nodes[i] for i in rng.choice(len(nodes), min(2, len(nodes)), replace=False)]
    for v in [*some, "absent"]:
        assert_close(LOAD(G, v, backend="graphblas", **kwargs), LOAD(G, v, **kwargs))
    cutoff = CUTOFFS[int(rng.integers(len(CUTOFFS)))]
    assert_close(EDGE(G, cutoff=cutoff, backend="graphblas"), EDGE(G, cutoff=cutoff))


@pytest.mark.parametrize(
    "graph",
    [
        nx.path_graph(1),
        nx.path_graph(2),
        nx.path_graph(3),
        nx.DiGraph([(0, 1)]),
        nx.Graph(),
        nx.DiGraph(),
        nx.empty_graph(4),
    ],
    ids=[
        "one node",
        "two nodes",
        "three nodes",
        "directed pair",
        "null",
        "null directed",
        "no edges",
    ],
)
@pytest.mark.parametrize("normalized", [True, False])
def test_small_graphs_are_scaled_as_networkx_scales_them(graph, normalized):
    """Two nodes or fewer are not scaled; NetworkX returns them as they are."""
    assert_close(
        LOAD(graph, normalized=normalized, backend="graphblas"), LOAD(graph, normalized=normalized)
    )
    for v in [*graph, "absent"]:
        assert_close(
            LOAD(graph, v, normalized=normalized, backend="graphblas"),
            LOAD(graph, v, normalized=normalized),
        )
    assert_close(EDGE(graph, backend="graphblas"), EDGE(graph))


def test_a_node_that_is_not_hashable_raises_as_networkx():
    G = nx.path_graph(4)
    want = outcome(partial(LOAD, G, [1]))
    assert want[0] == "raises"
    assert outcome(partial(LOAD, G, [1], backend="graphblas")) == want
    # With no nodes NetworkX never looks it up.
    assert LOAD(nx.Graph(), [1], backend="graphblas") == LOAD(nx.Graph(), [1]) == 0.0


@pytest.mark.parametrize("cutoff", [Decimal(1), Fraction(1, 2), "1", [1]])
@pytest.mark.parametrize("name", [NODE, EDGE_NAME])
def test_a_cutoff_that_is_not_a_number_is_declined(name, cutoff):
    G = nx.path_graph(4)
    assert isinstance(Dispatcher.can_run(name, (G,), {"cutoff": cutoff}), str)
    assert Dispatcher.can_run(name, (G,), {"cutoff": 2.5}) is True


@pytest.mark.parametrize("weight", [None, 2, 0.5, np.float32(0.5)])
def test_a_cutoff_past_the_floats_compares_as_networkx_s(weight):
    """10**400 is no float: NumPy raises comparing a float32 with it, Python compares exactly."""
    G = nx.path_graph(5)
    attr = None if weight is None else "weight"
    if attr:
        nx.set_edge_attributes(G, weight, attr)
    for cutoff in [10**400, np.int64(2)]:
        want = outcome(partial(LOAD, G, cutoff=cutoff, weight=attr))
        got = outcome(partial(LOAD, G, cutoff=cutoff, weight=attr, backend="graphblas"))
        if want[0] == "value":
            assert got[0] == "value"
            assert_close(got[1], want[1])
        else:
            assert got == want
    assert_close(EDGE(G, cutoff=10**400, backend="graphblas"), EDGE(G, cutoff=10**400))


DECLINED_WEIGHTS = {
    "two weights": [(0, 1, 1), (1, 2, 2), (0, 2, 3), (2, 3, 1)],
    "ties of floats": [(0, 1, 0.1), (1, 2, 0.2), (0, 2, 0.3), (2, 3, 0.1)],
    "zero": [(0, 1, 0), (1, 2, 0), (2, 3, 0)],
    "negative": [(0, 1, -1), (1, 2, -1)],
    "inf": [(0, 1, math.inf), (1, 2, math.inf)],
    "a negative self-loop": [(0, 1, 1), (1, 2, 1), (1, 1, -1)],
    "a zero self-loop": [(0, 1, 1), (1, 2, 1), (2, 3, 1), (2, 2, 0)],
    "an infinite self-loop": [(0, 1, 1.0), (1, 2, 1.0), (1, 1, math.inf)],
}


@pytest.mark.parametrize("graph", sorted(DECLINED_WEIGHTS))
@pytest.mark.parametrize("directed", [False, True])
def test_weights_networkx_walks_by_its_own_order_are_left_to_it(graph, directed):
    """NetworkX's Dijkstra predecessors follow its float sums and walk; it answers these."""
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(5))
    G.add_weighted_edges_from(DECLINED_WEIGHTS[graph])
    if graph == "an infinite self-loop" and directed:
        # Its matrix holds inf, heavier than the edges; an undirected one's holds NaN.
        assert_close(LOAD(G, weight="weight", backend="graphblas"), LOAD(G, weight="weight"))
        return
    with pytest.raises(NotImplementedError):
        LOAD(G, weight="weight", backend="graphblas")
    want = outcome(partial(LOAD, G, weight="weight"))
    with nx.config(backend_priority=["graphblas"], warnings_to_ignore={"cache"}):
        assert repr(outcome(partial(LOAD, G, weight="weight"))) == repr(want)
    # Unweighted, the same graph is served.
    assert_close(LOAD(G, backend="graphblas"), LOAD(G))


def test_one_weight_on_every_edge_is_served_with_networkx_s_cutoff():
    """NetworkX's Dijkstra keeps a length within the cutoff: 0.7 added, not multiplied."""
    G = nx.path_graph(12)
    nx.set_edge_attributes(G, 0.7, "weight")
    # 0.7 added ten times is 6.999999999999999, kept by a cutoff of 7 with an eleventh edge.
    for cutoff in [None, 0, False, -1, 0.7, 2.1, 6.999999999999999, 7, 7.7, math.nan, 10**30]:
        want = LOAD(G, weight="weight", cutoff=cutoff, normalized=False)
        assert_close(
            LOAD(G, weight="weight", cutoff=cutoff, normalized=False, backend="graphblas"), want
        )


def test_float32_weights_add_and_compare_as_networkx_s_do():
    """NumPy adds float32 to float32, and compares a float cutoff in float32."""
    G = nx.path_graph(12)
    nx.set_edge_attributes(G, np.float32(0.7), "weight")
    # Three float32 0.7s make float32(2.1), and 2.1 compares as float32(2.1): not past it.
    for cutoff in [2.1, 2.1000001, 2.0999999, np.float64(2.1), 4.9, 4.8999999, None]:
        want = LOAD(G, weight="weight", cutoff=cutoff, normalized=False)
        assert_close(
            LOAD(G, weight="weight", cutoff=cutoff, normalized=False, backend="graphblas"), want
        )


def test_heavy_weights_are_served_until_lengths_stop_rising():
    """1e308 added twice is inf, and a third time inf again: NetworkX's levels would tie."""
    G = nx.path_graph(5)
    nx.set_edge_attributes(G, 1e308, "weight")
    with pytest.raises(NotImplementedError):
        LOAD(G, weight="weight", backend="graphblas")
    # A cutoff that keeps only finite lengths is served.
    for cutoff in [1e308, 1.5e308]:
        want = LOAD(G, weight="weight", cutoff=cutoff)
        assert_close(LOAD(G, weight="weight", cutoff=cutoff, backend="graphblas"), want)


def test_a_self_loop_at_least_as_heavy_as_the_edges_is_served():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 2), (1, 2, 2), (2, 3, 2), (1, 1, 2), (2, 2, 5)])
    assert_close(LOAD(G, weight="weight", backend="graphblas"), LOAD(G, weight="weight"))
    G.add_edge(3, 3, weight=1)
    with pytest.raises(NotImplementedError):
        LOAD(G, weight="weight", backend="graphblas")


WEIGHT_KINDS = {
    "int and float": [1, 1.0, 1, 1],
    "float32 and float": [np.float32(0.5), 0.5, 0.5, 0.5],
    "int32": [np.int32(1)] * 4,
    "float16": [np.float16(1)] * 4,
    "bool": [True] * 4,
    "past int64": [2**63] * 4,
    "Fraction": [Fraction(1, 3)] * 4,
}


@pytest.mark.parametrize("kind", sorted(WEIGHT_KINDS))
def test_weights_of_another_kind_are_left_to_networkx(kind):
    """NetworkX adds a graph's weights as their own types; these are not added as one kind."""
    G = nx.path_graph(5)
    for (u, v), w in zip(G.edges, WEIGHT_KINDS[kind], strict=True):
        G[u][v]["weight"] = w
    assert isinstance(Dispatcher.can_run(NODE, (G,), {"weight": "weight"}), str)
    want = outcome(partial(LOAD, G, weight="weight"))
    with nx.config(backend_priority=["graphblas"], warnings_to_ignore={"cache"}):
        assert repr(outcome(partial(LOAD, G, weight="weight"))) == repr(want)


@pytest.mark.parametrize("weight", [["weight"], lambda u, v, d: 1], ids=["unhashable", "callable"])
@pytest.mark.parametrize("edges", [[(0, 1), (1, 2)], []], ids=["edges", "no edges"])
def test_a_weight_that_is_no_key_is_left_to_networkx(weight, edges):
    G = nx.Graph(edges)
    G.add_node(5)
    assert isinstance(Dispatcher.can_run(NODE, (G,), {"weight": weight}), str)
    want = outcome(partial(LOAD, G, weight=weight))
    with nx.config(backend_priority=["graphblas"], warnings_to_ignore={"cache"}):
        assert repr(outcome(partial(LOAD, G, weight=weight))) == repr(want)


@pytest.mark.parametrize("directed", [False, True])
def test_nodes_that_may_not_compare_are_left_to_networkx(directed):
    """NetworkX sorts each source's (level, node) pairs, so two nodes of one level meet."""
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_edges_from([(0, "a"), (0, "b"), ("a", 1), ("b", 1)])
    with pytest.raises(NotImplementedError):
        LOAD(G, backend="graphblas")
    want = outcome(partial(LOAD, G))
    with nx.config(backend_priority=["graphblas"], warnings_to_ignore={"cache"}):
        assert outcome(partial(LOAD, G)) == want
    # The edges' version sorts by level alone.
    assert_close(EDGE(G, backend="graphblas"), EDGE(G))


def test_tuples_of_numbers_compare_and_are_served():
    G = nx.grid_2d_graph(4, 5)
    assert_close(LOAD(G, backend="graphblas"), LOAD(G))
    H = nx.relabel_nodes(G, {(i, j): (i, str(j)) for i, j in G})
    assert_close(LOAD(H, backend="graphblas"), LOAD(H))
    K = nx.relabel_nodes(G, {(i, j): (i, str(j) if i else j) for i, j in G})
    with pytest.raises(NotImplementedError):
        LOAD(K, backend="graphblas")


def test_a_weighted_graph_reporting_another_adjacency_is_declined():
    class Reported(nx.Graph):
        def adjacency(self):
            return iter([])

    G = Reported(nx.path_graph(4))
    assert isinstance(Dispatcher.can_run(NODE, (G,), {"weight": "weight"}), str)
    assert Dispatcher.can_run(NODE, (G,), {}) is True


def test_weights_are_read_only_when_asked_for():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 5), (0, 2, 3), (2, 3, 2), (3, 4, 1)])
    assert_close(LOAD(G, backend="graphblas"), LOAD(G))
    assert_close(EDGE(G, backend="graphblas"), EDGE(G))


@pytest.mark.parametrize("chunksize", [1, 2, 5])
def test_small_batches_give_the_same_loads(chunksize):
    H = nx.gnm_random_graph(30, 70, seed=4, directed=True)
    G = DiGraph.from_networkx(H)
    for levels in [None, 2]:
        want = algorithms.load_centrality(G, levels=levels)
        got = algorithms.load_centrality(G, levels=levels, chunksize=chunksize)
        assert got.isclose(want, rel_tol=REL)
        want = algorithms.edge_load_centrality(G, levels=levels)
        got = algorithms.edge_load_centrality(G, levels=levels, chunksize=chunksize)
        assert got.isclose(want, rel_tol=REL)


def test_a_direct_call_declines_what_dispatch_declines():
    from graphblas_algorithms import nxapi

    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1.0)])
    with pytest.raises(NotImplementedError, match="several types"):
        nxapi.load_centrality(G, weight="weight")
    # Converted directly, a function would weigh every edge 1.
    with pytest.raises(NotImplementedError, match="weight of function"):
        nxapi.load_centrality(G, weight=lambda u, v, d: d["weight"])
    with pytest.raises(NotImplementedError, match="cutoff of str"):
        nxapi.edge_load_centrality(G, cutoff="1")
    assert nxapi.load_centrality is nxapi.centrality.load.newman_betweenness_centrality


def test_a_backend_graph_is_answered():
    H = nx.karate_club_graph()
    G = Graph.from_networkx(H)
    assert_close(LOAD(G), LOAD(H))
    assert_close(LOAD(G, 0, normalized=False), LOAD(H, 0, normalized=False))
    assert_close(EDGE(G), EDGE(H))
