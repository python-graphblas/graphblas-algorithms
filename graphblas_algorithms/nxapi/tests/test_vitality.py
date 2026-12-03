"""closeness_vitality against NetworkX: the same values, of the same types, in node order."""

import math
from contextlib import contextmanager
from decimal import Decimal

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms import vitality
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


@contextmanager
def graphblas_first(fallback=True):
    """NetworkX's dispatcher with this backend first, as a user who installs it meets it."""
    config = nx.config
    saved = list(config.backend_priority.algos), config.fallback_to_nx
    config.backend_priority.algos = ["graphblas"]
    config.fallback_to_nx = fallback
    try:
        yield
    finally:
        config.backend_priority.algos, config.fallback_to_nx = saved


def answer(**kwargs):
    """`closeness_vitality`, or the exception's exact type and message."""
    try:
        return nx.closeness_vitality(**kwargs)
    except Exception as exc:
        return type(exc), str(exc)


def assert_same(got, want, wiener=1.0):
    """The same keys in the same order, each value of NetworkX's type.

    Ints are exact. Floats are within 1e-9 of the Wiener index: each is the difference of two
    sums over every pair of nodes, added in another order here.
    """
    if isinstance(want, dict):
        assert list(got) == list(want)
        for key in want:
            assert_same(got[key], want[key], wiener)
        return
    assert type(got) is type(want)
    if isinstance(want, float) and math.isnan(want):
        assert math.isnan(got)
    elif isinstance(want, float) and math.isfinite(want):
        assert got == pytest.approx(want, abs=1e-9 * max(abs(wiener), 1.0))
    else:
        assert got == want


def compare(G, **kwargs):
    want = nx.closeness_vitality(G, **kwargs, backend="networkx")
    got = nx.closeness_vitality(G, **kwargs, backend="graphblas")
    whole = nx.wiener_index(G, weight=kwargs.get("weight"), backend="networkx")
    assert_same(got, want, whole if math.isfinite(whole) else 1.0)
    return got


def weigh(G, kind, seed):
    rng = np.random.default_rng(seed)
    for u, v in G.edges:
        if kind == "int":
            G[u][v]["weight"] = int(rng.integers(1, 7))
        elif kind == "int with 0":
            G[u][v]["weight"] = int(rng.integers(0, 4))
        elif kind == "float":
            G[u][v]["weight"] = float(rng.choice([0.1, 0.25, 0.7, 1.5, 3.3]))
        elif kind == "inf":
            G[u][v]["weight"] = math.inf if rng.random() < 0.3 else 1.0
        elif kind == "some missing" and rng.random() < 0.6:
            G[u][v]["weight"] = int(rng.choice([2, 3]))
        elif kind == "all 2":
            G[u][v]["weight"] = 2
        elif kind == "all 0.1":
            G[u][v]["weight"] = 0.1
    return G


def graphs(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 22))
    s = int(rng.integers(0, 2**31))
    return {
        "gnp sparse": nx.gnp_random_graph(n, 1.5 / n, seed=s),
        "gnp dense": nx.gnp_random_graph(n, 0.4, seed=s),
        "tree": (
            nx.from_prufer_sequence(rng.integers(0, n, n - 2).tolist())
            if n > 2
            else nx.path_graph(n)
        ),
        "barbell": nx.barbell_graph(int(rng.integers(2, 6)), int(rng.integers(0, 4))),
        "cut vertices": nx.connected_watts_strogatz_graph(max(n, 5), 2, 0.3, seed=s),
        "directed sparse": nx.gnp_random_graph(n, 2.0 / n, seed=s, directed=True),
        "directed dense": nx.gnp_random_graph(n, 0.35, seed=s, directed=True),
        "directed cycle": nx.cycle_graph(max(n, 3), create_using=nx.DiGraph),
    }


FAMILIES = list(graphs(0))
KINDS = ["none", "int", "int with 0", "float", "inf", "some missing", "all 2", "all 0.1"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", range(3))
def test_random_graphs_match_networkx(seed, family, kind):
    G = weigh(graphs(seed)[family], kind, seed)
    weight = None if kind == "none" else "weight"
    compare(G, weight=weight)
    nodes = list(G)
    compare(G, weight=weight, node=nodes[seed % len(nodes)])
    compare(G, weight=weight, node="not a node")
    compare(G, weight=weight, wiener_index=[5, 2.5, math.inf][seed])


def test_a_node_whose_removal_disconnects_gets_minus_inf():
    got = compare(nx.path_graph(3))
    assert got == {0: 3.0, 1: -math.inf, 2: 3.0}


def test_a_disconnected_graph_gives_inf_for_an_isolated_node_and_nan_elsewhere():
    G = nx.path_graph(3)
    G.add_node(9)
    got = compare(G)
    assert math.isnan(got[0])
    assert got[9] == math.inf


def test_an_infinite_weight_makes_a_connected_remainder_infinite():
    """Infinite lengths count however the graph is connected: inf - inf is nan."""
    G = nx.cycle_graph(4)
    G[0][1]["weight"] = math.inf
    assert compare(G, weight="weight") == {0: 6.0, 1: 6.0, 2: -math.inf, 3: -math.inf}
    nx.set_edge_attributes(G, math.inf, "weight")
    assert all(math.isnan(value) for value in compare(G, weight="weight").values())
    # Without either node of an infinite edge the one left has an index of 0.
    assert compare(nx.Graph([(0, 1, {"weight": math.inf})]), weight="weight") == {
        0: math.inf,
        1: math.inf,
    }


def test_an_infinite_length_to_a_node_whose_row_is_searched_again():
    """Every row is searched again, as `z` has no strictly nearer parent from any source.

    Only the lengths to and from `p` are infinite, so without `p` the index is finite.
    """
    G = nx.cycle_graph(4)
    nx.set_edge_attributes(G, 1, "weight")
    G.add_edge(0, "p", weight=math.inf)
    G.add_edge(1, "z", weight=0)
    assert compare(G, weight="weight")["p"] == math.inf


def test_ints_mixed_with_floats_give_floats_of_networkx_s_value():
    """One matrix holds one type; NetworkX's sum is an int where no float is on any path."""
    G = nx.DiGraph(nx.cycle_graph(4))
    nx.set_edge_attributes(G, 2, "weight")
    G.add_edge(0, 2, weight=9.5)  # on no shortest path
    want = nx.closeness_vitality(G, weight="weight", backend="networkx")
    got = nx.closeness_vitality(G, weight="weight", backend="graphblas")
    assert want == got
    assert {type(value) for value in want.values()} == {int}
    assert {type(value) for value in got.values()} == {float}


@pytest.mark.parametrize("weight", [None, "weight"])
def test_a_directed_graph_of_integer_lengths_gives_ints(weight):
    G = nx.DiGraph(nx.cycle_graph(4))
    nx.set_edge_attributes(G, 3, "weight")
    got = compare(G, weight=weight)
    assert all(type(value) is int for value in got.values())


def test_two_nodes():
    assert compare(nx.path_graph(2)) == {0: 1.0, 1: 1.0}
    assert compare(nx.DiGraph([(0, 1), (1, 0)])) == {0: 2, 1: 2}
    assert compare(nx.empty_graph(2)) == {0: math.inf, 1: math.inf}


def test_a_given_wiener_index_is_used_as_it_is():
    G = nx.cycle_graph(4)
    assert type(compare(G, wiener_index=np.int64(100))[0]) is np.float64
    assert compare(nx.DiGraph(G), wiener_index=Decimal(1))[0] == Decimal(-7)
    assert compare(G, node="not a node", wiener_index=5) == 5 - nx.wiener_index(G)
    want = answer(G=G, wiener_index=Decimal(1), backend="networkx")
    assert answer(G=G, wiener_index=Decimal(1), backend="graphblas") == want
    assert want[0] is TypeError


def test_zero_weights_whose_nodes_hang_off_one_node():
    """Without `s`'s neighbor `v`, `a` and `b` are reached the long way.

    Before `v` is removed, `a` and `b` are each other's parent over a weight of 0 as well as
    `v`'s, so neither has `v` as its one parent; only a parent strictly nearer counts.
    """
    G = nx.Graph()
    G.add_weighted_edges_from(
        [("s", "v", 1), ("v", "a", 0), ("v", "b", 0), ("a", "b", 0), ("s", "x", 5), ("x", "a", 5)]
    )
    got = compare(G, weight="weight")
    assert got["v"] < 0


@pytest.mark.parametrize("rows", [1, 2, 3])
def test_batches_of_any_size_give_the_same_answer(monkeypatch, rows):
    G = nx.connected_watts_strogatz_graph(17, 4, 0.3, seed=3)
    weigh(G, "int", 3)
    monkeypatch.setattr(vitality, "_rows_per_batch", lambda n, m=0: rows)
    compare(G)
    compare(G, weight="weight")
    compare(nx.DiGraph(G), weight="weight")


@pytest.mark.parametrize("weight", [None, "weight"])
def test_a_row_is_searched_again_only_where_the_node_is_a_sole_parent(monkeypatch, weight):
    """No node of a complete graph is any node's one parent, so no row is searched again."""
    removed_rows = []
    stats = vitality._Lengths.stats

    def counting(self, sources, removed=None):
        if removed is not None:
            removed_rows.append(len(sources))
        return stats(self, sources, removed)

    monkeypatch.setattr(vitality._Lengths, "stats", counting)
    G = nx.complete_graph(12)
    nx.set_edge_attributes(G, {edge: 1 + i % 2 for i, edge in enumerate(G.edges)}, "weight")
    if weight is None:
        compare(G)
        assert removed_rows == []
    removed_rows.clear()
    G = nx.cycle_graph(12)
    nx.set_edge_attributes(G, 1.5, "weight")
    G[0][1]["weight"] = 1.25  # values that differ: lengths, not hops
    compare(G, weight=weight)
    if weight is None:
        # From each source a node is the one parent of the next node round, but for the two
        # next to the far node, which has both as parents: 8 of the 11 other nodes.
        assert sum(removed_rows) == 12 * 8
    else:
        assert 0 < sum(removed_rows) < 12 * 11


def test_a_graph_of_fewer_than_two_nodes_is_left_to_networkx():
    for G in [nx.empty_graph(0), nx.empty_graph(1)]:
        assert isinstance(Dispatcher.can_run("closeness_vitality", (G,), {}), str)
        with graphblas_first():
            assert answer(G=G) == answer(G=G, backend="networkx")
    with graphblas_first():
        assert nx.closeness_vitality(nx.empty_graph(0), wiener_index=5) == {}


def test_an_unhashable_node_is_left_to_networkx():
    G = nx.cycle_graph(4)
    assert isinstance(Dispatcher.can_run("closeness_vitality", (G,), {"node": [1]}), str)
    with graphblas_first(fallback=False):
        assert answer(G=G, node=[1]) == answer(G=G, node=[1], backend="networkx")


@pytest.mark.parametrize(("G", "node"), [(nx.empty_graph(1), None), (nx.cycle_graph(4), [1])])
def test_a_direct_call_refuses_what_networkx_is_left(G, node):
    with pytest.raises(NotImplementedError):
        nxapi.closeness_vitality(G, node=node)


@pytest.mark.parametrize("value", [-1, -1.5, -math.inf, math.nan, np.float32(1.5), True], ids=repr)
def test_weights_dijkstra_cannot_take_or_another_type_are_left_to_networkx(value):
    G = nx.cycle_graph(5)
    nx.set_edge_attributes(G, 1, "weight")
    G[1][2]["weight"] = value
    if isinstance(value, np.float32) or value is True:
        nx.set_edge_attributes(G, value, "weight")
    with pytest.raises(NotImplementedError):
        nx.closeness_vitality(G, weight="weight", backend="graphblas")
    with graphblas_first():
        # NetworkX's own closeness_vitality, which asks the dispatcher for each Wiener index.
        want = answer(G=G, weight="weight", backend="networkx")
        got = answer(G=G, weight="weight")
    if isinstance(want, dict):
        assert_same(got, want)
    else:
        assert got == want


@pytest.mark.parametrize("loop", [math.nan, math.inf])
def test_a_nan_or_infinite_self_loop_is_served(loop):
    """NetworkX's own conversion holds an undirected self-loop of inf as NaN."""
    G = nx.cycle_graph(5)
    nx.set_edge_attributes(G, 1.5, "weight")
    G.add_edge(2, 2, weight=loop)
    compare(G, weight="weight")


def test_a_negative_self_loop_is_left_to_networkx():
    G = nx.cycle_graph(5)
    G.add_edge(2, 2, weight=-1)
    with graphblas_first():
        assert answer(G=G, weight="weight") == answer(G=G, weight="weight", backend="networkx")


def test_integer_weights_whose_sums_could_pass_64_bits_raise_overflow_error():
    G = nx.cycle_graph(5)
    nx.set_edge_attributes(G, 1, "weight")
    G[0][1]["weight"] = 2**60
    with pytest.raises(OverflowError):
        nx.closeness_vitality(G, weight="weight", backend="graphblas")
