"""The Dijkstra length names: NetworkX's targets and lengths for each source, or a decline.

Lengths are compared exactly where they are integers and within rounding where they are
floats. Each dict's order is the backend's own: the sources, then by increasing length.
"""

import math
from decimal import Decimal
from fractions import Fraction
from functools import partial
from itertools import pairwise

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import DiGraph, Graph, nxapi
from graphblas_algorithms.algorithms.shortest_paths import weighted
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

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


# single_source_dijkstra_path_length, multi_source_dijkstra_path_length, dijkstra_path_length

SS = nx.single_source_dijkstra_path_length
MS = nx.multi_source_dijkstra_path_length
PAIR = nx.dijkstra_path_length
SOURCE_NAMES = [
    "single_source_dijkstra_path_length",
    "multi_source_dijkstra_path_length",
    "dijkstra_path_length",
]


def outcome(f):
    """What `f()` gives: its value, or its exception's type and args."""
    try:
        return ("value", f())
    except Exception as exc:
        return ("raises", type(exc), exc.args)


def assert_from_sources(got, want, sources, rel=1e-12):
    """NetworkX's keys exactly and its lengths within `rel`, the sources first, as given, at 0."""
    assert got.keys() == want.keys()
    assert got == near(want, rel)
    firsts = list(dict.fromkeys(sources))
    keys = list(got)
    assert keys[: len(firsts)] == firsts
    assert [type(key) for key in keys[: len(firsts)]] == [type(key) for key in firsts]
    assert all(type(got[key]) is int and got[key] == 0 for key in firsts)
    assert all(a <= b for a, b in pairwise(list(got.values())[len(firsts) :]))


def pick(rng, values):
    return values[int(rng.integers(len(values)))]


def sample(rng, values, k):
    return [values[i] for i in rng.choice(len(values), min(k, len(values)), replace=False)]


def draw_weight(rng, kind):
    if kind == "ints":
        return int(rng.integers(10))
    if kind == "big ints":
        return int(rng.integers(2**40))
    if kind == "floats":
        return float(rng.random()) * 10
    if kind == "tenths":
        return pick(rng, [0.1, 0.2, 0.3, 0.7])
    if kind == "float32":
        return np.float32(pick(rng, [0.1, 0.2, 0.3, 1.5]))
    if kind == "zero or one":
        return pick(rng, [0, 1])
    if kind == "with inf":
        return pick(rng, [0.5, 1.0, 2.5, math.inf])
    if kind == "mixed":
        return pick(rng, [1, 2, 0.5, 1.25])
    return pick(rng, [None, 1, 3])  # "some missing": NetworkX reads a missing weight as 1


WEIGHT_KINDS = ["ints", "big ints", "floats", "tenths", "float32", "zero or one", "with inf"]
WEIGHT_KINDS += ["mixed", "some missing"]


def random_graph(seed):
    """A small graph, directed or not, its nodes ints or strings in a shuffled order."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 26))
    directed = rng.random() < 0.5
    kind = WEIGHT_KINDS[seed % len(WEIGHT_KINDS)]
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(rng.permutation(n).tolist())
    for _ in range(int(rng.integers(3 * n + 1))):
        u, v = rng.integers(n, size=2).tolist()
        w = draw_weight(rng, kind)
        if u == v and not directed and w == math.inf:
            continue  # NetworkX's matrix holds NaN there: declined (see below)
        if w is None:
            G.add_edge(u, v)
        else:
            G.add_edge(u, v, weight=w)
    if seed % 3 == 0:
        G = nx.relabel_nodes(G, {i: f"n{i}" for i in range(n)})
    return G, kind, rng


def assert_pair_as_networkx(G, H, source, target, rel=1e-12):
    """`dijkstra_path_length` on `G` as NetworkX's on `H`: ints exactly, floats within `rel`."""
    want = outcome(partial(PAIR, H, source, target))
    got = outcome(partial(PAIR, G, source, target, backend="graphblas"))
    if want[0] == "value" and type(want[1]) is not int:
        assert got[0] == "value"
        assert got[1] == pytest.approx(want[1], rel)
    else:
        assert got == want


@pytest.mark.parametrize("seed", range(330))
def test_random_graphs_from_sources_as_networkx(seed):
    G, kind, rng = random_graph(seed)
    rel = 1e-6 if kind == "float32" else 1e-12
    nodes = list(G)
    cutoff = pick(rng, [None, None, 0, 1, 2.5, 7, 0.65, -1, math.nan, math.inf, np.float64(3.5)])
    for source in sample(rng, nodes, 3):
        want = SS(G, source, cutoff=cutoff)
        got = SS(G, source, cutoff=cutoff, backend="graphblas")
        assert_from_sources(got, want, [source], rel)
        if cutoff is None:
            assert_shortest(G, source, got, 1e-6)
        for target in sample(rng, nodes, 4):
            assert_pair_as_networkx(G, G, source, target, rel)
    for _ in range(2):
        sources = [pick(rng, nodes) for _ in range(int(rng.integers(1, 5)))]
        want = MS(G, sources, cutoff=cutoff)
        got = MS(G, sources, cutoff=cutoff, backend="graphblas")
        assert_from_sources(got, want, sources, rel)


def errors_graph():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 2), (1, 2, 3), (0, 3, 1)])
    G.add_node(9)
    return G


ERRORS = {
    "single source missing": (SS, (7,)),
    "single source unhashable": (SS, ([0],)),
    "a missing source among sources": (MS, ([0, 7, 8],)),
    "an unhashable source among sources": (MS, ([[0]],)),
    "sources empty": (MS, ([],)),
    "sources an empty set": (MS, (set(),)),
    "sources a falsy int": (MS, (0,)),
    "sources an int": (MS, (5,)),
    "sources a generator": (MS, "generator"),
    "sources a generator with a missing node": (MS, "generator with 7"),
    "sources repeated": (MS, ([2, 0, 2],)),
    "a source equal to a node": (MS, ([1.0, True],)),
    "pair source missing": (PAIR, (7, 0)),
    "pair both missing and equal": (PAIR, (7, 7)),
    "pair source is target": (PAIR, (0, 0)),
    "pair source equals target": (PAIR, (1, 1.0)),
    "pair target missing": (PAIR, (0, 7)),
    "pair target unreachable": (PAIR, (0, 9)),
    "pair target reachable": (PAIR, (0, 2)),
}


@pytest.mark.parametrize("case", sorted(ERRORS))
def test_errors_and_edge_cases_as_networkx(case):
    f, args = ERRORS[case]
    G = errors_graph()

    def call(**kwargs):
        if args == "generator":
            return f(G, (s for s in [0, 2]), **kwargs)
        if args == "generator with 7":
            return f(G, (s for s in [0, 7]), **kwargs)
        return f(G, *args, **kwargs)

    want = outcome(call)
    got = outcome(lambda: call(backend="graphblas"))
    assert got == want
    assert repr(got) == repr(want)  # keys of the same types, as `1.0` and `True`


def test_an_unhashable_target_is_left_to_networkx():
    """NetworkX compares it with each node it reaches before it looks it up."""
    G = errors_graph()
    reason = Dispatcher.can_run("dijkstra_path_length", (G, 0, [7]), {})
    assert isinstance(reason, str)
    assert "hashable" in reason
    want = outcome(lambda: PAIR(G, 0, [7]))
    with nx.config(backend_priority=["graphblas"]):
        assert outcome(lambda: PAIR(G, 0, [7])) == want


@pytest.mark.parametrize("graph", sorted(NEGATIVE_OR_NAN))
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", SOURCE_NAMES)
def test_negative_and_nan_weights_from_sources_are_left_to_networkx(graph, directed, name):
    """NetworkX's answer, ValueError included, follows its walk; it answers them itself."""
    G = in_node_order(NEGATIVE_OR_NAN[graph], 4, directed)
    f = getattr(nx, name)
    args = {"dijkstra_path_length": (0, 3), "multi_source_dijkstra_path_length": ([0, 3],)}
    args = args.get(name, (0,))
    with pytest.raises(NotImplementedError) as info:
        f(G, *args, backend="graphblas")
    assert "negative or NaN" in f"{info.value} {info.value.__cause__}"
    want = outcome(lambda: f(G, *args, backend="networkx"))
    with nx.config(backend_priority=["graphblas"], warnings_to_ignore={"cache"}):
        got = outcome(lambda: f(G, *args))
    assert repr(got) == repr(want)


@pytest.mark.parametrize("graph", sorted(NEGATIVE_OR_NAN))
def test_a_source_that_is_its_target_is_at_zero_whatever_the_weights(graph):
    """NetworkX answers 0 before it walks, so nothing is left to it."""
    G = in_node_order(NEGATIVE_OR_NAN[graph], 4)
    assert outcome(partial(PAIR, G, 1, 1.0, backend="graphblas")) == ("value", 0)
    assert PAIR(G, 1, 1.0) == 0


@pytest.mark.parametrize("weights", [None, (1, 2), (0.1, 0.7), (0, 3)])
@pytest.mark.parametrize("directed", [False, True])
def test_a_path_from_end_to_end_takes_a_round_per_edge(weights, directed):
    """The longest walk a least length needs has an edge fewer than the graph has nodes."""
    n = 9
    edges = [(i, i + 1, None if weights is None else weights[i % 2]) for i in range(n - 1)]
    G = in_node_order(edges, n, directed)
    for source in [0, n - 1]:
        assert_from_sources(SS(G, source, backend="graphblas"), SS(G, source), [source])
        assert_pair_as_networkx(G, G, source, n - 1 - source)
    assert_from_sources(MS(G, [0, 4], backend="graphblas"), MS(G, [0, 4]), [0, 4])


@pytest.mark.parametrize("weights", [None, (1, 2), (0.5, 0.25)])
def test_the_walk_to_a_target_goes_no_farther_than_its_length(weights):
    """Weights are not negative, so a walk past the target's length cannot shorten it."""
    edges = [(i, i + 1, None if weights is None else weights[i % 2]) for i in range(8)]
    G = Graph.from_networkx(in_node_order(edges, 9), weight="weight")
    d = weighted._dijkstra_vector(G, [0], dst_id=3)
    assert d.to_coo()[0].tolist() == [0, 1, 2, 3]
    assert d.get(3) == nx.dijkstra_path_length(in_node_order(edges, 9), 0, 3)


@pytest.mark.parametrize("directed", [False, True])
def test_an_inf_self_loop_is_served_where_its_matrix_holds_inf(directed):
    """An undirected one is NaN in NetworkX's matrix, so declined; NetworkX's answer is the same."""
    G = in_node_order([(0, 0, math.inf), (0, 1, 1.5), (1, 2, math.inf)], 3, directed)
    want = SS(G, 0)
    if directed:
        assert_from_sources(SS(G, 0, backend="graphblas"), want, [0])
    else:
        with pytest.raises(NotImplementedError):
            SS(G, 0, backend="graphblas")
    with nx.config(backend_priority=["graphblas"], warnings_to_ignore={"cache"}):
        assert_from_sources(SS(G, 0), want, [0])


CUTOFFS = [None, -math.inf, -1, -0.5, 0, 1, 2.5, 3, 5, math.nan, math.inf, True]
CUTOFFS += [np.int64(3), np.float64(2.5)]


@pytest.mark.parametrize("weights", ["int", "float"])
@pytest.mark.parametrize("cutoff", CUTOFFS)
def test_a_cutoff_from_sources_keeps_what_networkx_keeps(weights, cutoff):
    edges = [(0, 1, 2), (1, 2, 3), (0, 3, 1), (3, 4, 2), (4, 2, 0)]
    if weights == "float":
        edges = [(u, v, w / 2) for u, v, w in edges]
    G = in_node_order(edges, 6)
    assert Dispatcher.can_run(SOURCE_NAMES[0], (G, 0), {"cutoff": cutoff}) is True
    for source in G:
        want = SS(G, source, cutoff=cutoff)
        assert_from_sources(SS(G, source, cutoff=cutoff, backend="graphblas"), want, [source])
    for sources in [[0], [5, 2], [4, 0, 4], {1, 3}]:
        want = MS(G, sources, cutoff=cutoff)
        assert_from_sources(MS(G, sources, cutoff=cutoff, backend="graphblas"), want, sources)


@pytest.mark.parametrize(
    "cutoff",
    [Decimal(1), Fraction(1, 3), np.float32(0.5), 2**53, -(2**60), np.int64(2**60), "1"],
)
@pytest.mark.parametrize("name", SOURCE_NAMES[:2])
def test_a_cutoff_from_sources_that_compares_unlike_a_matrix_is_declined(name, cutoff):
    G = in_node_order(GRAPHS["unit grid"][0], 16)
    args = (G, [0]) if name.startswith("multi") else (G, 0)
    assert isinstance(Dispatcher.can_run(name, args, {"cutoff": cutoff}), str)


@pytest.mark.parametrize("name", SOURCE_NAMES)
def test_a_weight_function_or_another_adjacency_from_sources_is_declined(name):
    class Reported(nx.Graph):
        def adjacency(self):
            return iter([])

    args = {"dijkstra_path_length": (0, 3), "multi_source_dijkstra_path_length": ([0],)}
    args = args.get(name, (0,))
    G = nx.path_graph(4)
    assert Dispatcher.can_run(name, (G, *args), {}) is True
    assert isinstance(Dispatcher.can_run(name, (G, *args), {"weight": lambda u, v, d: 1}), str)
    assert isinstance(Dispatcher.can_run(name, (Reported(G), *args), {}), str)


@pytest.mark.parametrize("graph", ["ties", "directed integers", "tenths grid", "inf weights"])
def test_a_backend_graph_from_sources_is_answered(graph):
    edges, n, directed = GRAPHS[graph]
    H = in_node_order(edges, n, directed)
    G = (DiGraph if directed else Graph).from_networkx(H, weight="weight")
    for source in H:
        assert_from_sources(SS(G, source), SS(H, source), [source])
        for target in H:
            assert_pair_as_networkx(G, H, source, target)
    assert_from_sources(MS(G, [3, 1]), MS(H, [3, 1]), [3, 1])


def test_float32_lengths_from_sources():
    edges = [(u, v, np.float32(w)) for u, v, w in GRAPHS["tenths grid"][0]]
    G = in_node_order(edges, 16)
    assert_from_sources(SS(G, 0, backend="graphblas"), SS(G, 0), [0], rel=1e-6)
    assert PAIR(G, 0, 15, backend="graphblas") == pytest.approx(PAIR(G, 0, 15), rel=1e-6)


@pytest.mark.parametrize("name", SOURCE_NAMES)
def test_integer_sums_that_could_overflow_raise_from_sources(name):
    G = nx.path_graph(4)
    nx.set_edge_attributes(G, 2**61, "weight")
    args = {"dijkstra_path_length": (0, 3), "multi_source_dijkstra_path_length": ([0],)}
    with pytest.raises(OverflowError):
        getattr(nxapi, name)(G, *args.get(name, (0,)))


def test_the_walk_is_checked_once_per_graph(monkeypatch):
    """NetworkX's own loops, as in its all_pairs_dijkstra_path_length, ask one source at a time."""
    from graphblas_algorithms.nxapi.shortest_paths import weighted as api

    calls = []
    check = api._negative_or_nan
    monkeypatch.setattr(api, "_negative_or_nan", lambda G: calls.append(G) or check(G))
    G = Graph.from_networkx(in_node_order(GRAPHS["integer grid"][0], 16), weight="weight")
    for source in G:
        nxapi.single_source_dijkstra_path_length(G, source)
    assert len(calls) == 1


@pytest.mark.parametrize("name", SOURCE_NAMES)
def test_should_run_leaves_a_walk_from_sources_to_networkx(name):
    """Converting the graph costs about what NetworkX's walk does (see `_one_walk`)."""
    G = nx.path_graph(4)
    args = {"dijkstra_path_length": (0, 3), "multi_source_dijkstra_path_length": ([0],)}
    reason = Dispatcher.should_run(name, (G, *args.get(name, (0,))), {})
    assert isinstance(reason, str)
    assert "networkx" in reason
    assert Dispatcher.should_run(NAME, (G,), {}) is True


SHORTEST_PATH_LENGTH = {
    "source": ((1,), {}),
    "target": ((), {"target": 1}),
    "pair": ((1, 7), {}),
}


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("directed", [False, True])
def test_shortest_path_length_dispatches_through_these_names(directed, gated, monkeypatch):
    """NetworkX's shortest_path_length calls them by name, so it is served where they are.

    That is with this backend first and `should_run` set aside; with it, NetworkX answers.
    """
    G = in_node_order(GRAPHS["directed integers"][0], 12, directed)
    want = {
        key: nx.shortest_path_length(G, *args, weight="weight", **kwargs)
        for key, (args, kwargs) in SHORTEST_PATH_LENGTH.items()
    }
    served = []
    for name in SOURCE_NAMES:
        original = getattr(Dispatcher, name)

        def spy(*args, _original=original, _name=name, **kwargs):
            served.append(_name)
            return _original(*args, **kwargs)

        spy._can_run = original._can_run
        spy._should_run = original._should_run
        monkeypatch.setattr(Dispatcher, name, staticmethod(spy))
    if not gated:
        monkeypatch.setattr(Dispatcher, "should_run", staticmethod(lambda name, args, kwargs: True))
    with nx.config(backend_priority=["graphblas"], warnings_to_ignore={"cache"}):
        got = {
            key: nx.shortest_path_length(G, *args, weight="weight", **kwargs)
            for key, (args, kwargs) in SHORTEST_PATH_LENGTH.items()
        }
    assert served == ([] if gated else [SOURCE_NAMES[0], SOURCE_NAMES[0], SOURCE_NAMES[2]])
    if gated:
        assert got == want
    else:
        assert_from_sources(got["source"], want["source"], [1])
        assert_from_sources(got["target"], want["target"], [1])
        assert got["pair"] == want["pair"]
