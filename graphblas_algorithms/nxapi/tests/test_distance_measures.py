"""The distance measures against NetworkX: the same values and types, in any order.

Eccentricities are compared as dicts, and center and periphery as sets of nodes: the order
NetworkX lists them in follows its node order, which the backend's need not.
"""

import math

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

ECCENTRICITY_NAMES = ["center", "diameter", "eccentricity", "periphery", "radius"]
FROM_ECCENTRICITY = ["center", "diameter", "periphery", "radius"]


def typed(value):
    """`value` with each scalar's type beside it; a dict as a dict, and a list as a set."""
    if isinstance(value, dict):
        return {key: (type(val).__name__, val) for key, val in value.items()}
    if isinstance(value, list):
        assert len(set(value)) == len(value), "a node listed twice"
        return "list", set(value)
    return type(value).__name__, value


def _approx(value):
    """`value` with every float in it replaced by an approximate match, to a relative 1e-12."""
    if isinstance(value, float):
        return pytest.approx(value, rel=1e-12)
    if isinstance(value, dict):
        return {k: _approx(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_approx(v) for v in value)
    if isinstance(value, list):
        return [_approx(v) for v in value]
    return value


def answer(name, G, **kwargs):
    return getattr(nx, name)(G, **kwargs)


def assert_same(name, G, **kwargs):
    got = typed(answer(name, G, backend="graphblas", **kwargs))
    assert got == _approx(typed(answer(name, G, **kwargs)))


def raised(name, G, **kwargs):
    with pytest.raises((nx.NetworkXException, ValueError)) as info:
        answer(name, G, **kwargs)
    return type(info.value), str(info.value)


def weighted(G, weights=(1.0, 2.0, 3.5, 0.5)):
    H = G.copy()
    for i, (_u, _v, data) in enumerate(H.edges(data=True)):
        data["cost"] = weights[i % len(weights)]
    return H


def chorded_cycle():
    return nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])


UNDIRECTED = {
    "one node": lambda: nx.empty_graph(1),
    "a self-loop alone": lambda: nx.Graph([(0, 0)]),
    "path": lambda: nx.path_graph(6),
    "cycle": lambda: nx.cycle_graph(7),
    "complete": lambda: nx.complete_graph(5),
    "star": lambda: nx.star_graph(4),
    "balanced tree": lambda: nx.balanced_tree(2, 3),
    "lollipop": lambda: nx.lollipop_graph(4, 3),
    "karate": nx.karate_club_graph,
    "tuple keys": lambda: nx.grid_2d_graph(3, 4),
    "self-loops": lambda: nx.Graph([(0, 1), (1, 2), (2, 3), (0, 0), (2, 2)]),
    "string keys": lambda: nx.Graph([("x", "y"), ("y", "z"), ("z", "w"), ("w", "y")]),
}
DIRECTED = {
    "chorded cycle": chorded_cycle,
    "two cycles joined": lambda: nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)]),
    "self-loops": lambda: nx.DiGraph([*chorded_cycle().edges, (1, 1), (3, 3)]),
    "string keys": lambda: nx.DiGraph([("a", "b"), ("b", "c"), ("c", "a"), ("a", "d"), ("d", "b")]),
}
GRAPHS = {
    **{f"undirected {shape}": make for shape, make in UNDIRECTED.items()},
    **{f"directed {shape}": make for shape, make in DIRECTED.items()},
    "directed one node": lambda: nx.empty_graph(1, create_using=nx.DiGraph),
}
WEIGHTS = pytest.mark.parametrize("weight", [None, "cost"], ids=["unweighted", "weighted"])


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
@pytest.mark.parametrize("shape", sorted(GRAPHS))
@WEIGHTS
def test_matches_networkx(name, shape, weight):
    G = GRAPHS[shape]()
    assert_same(name, G if weight is None else weighted(G), weight=weight)


@pytest.mark.parametrize("shape", sorted(DIRECTED))
@WEIGHTS
def test_directed_reads_the_paths_out_of_a_node(shape, weight):
    G = DIRECTED[shape]()
    G = G if weight is None else weighted(G)
    truth = nx.eccentricity(G, weight=weight)
    assert truth != nx.eccentricity(G.reverse(), weight=weight), "the orientations agree here"
    assert nx.eccentricity(G, weight=weight, backend="graphblas") == truth


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
@pytest.mark.parametrize(
    "weights", [(1, 2, 3, 4), (0, 2, 0, 1)], ids=["integer weights", "zero weights"]
)
def test_integer_weights(name, weights):
    assert_same(name, weighted(nx.karate_club_graph(), weights), weight="cost")


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
def test_an_edge_without_the_attribute_has_length_one(name):
    G = nx.Graph([(0, 1, {"cost": 4}), (1, 2), (2, 3, {"cost": 2}), (3, 0)])
    assert_same(name, G, weight="cost")
    assert answer(name, G, weight="cost") != answer(name, G)  # the attribute is read


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
def test_an_attribute_no_edge_carries_is_the_unweighted_graph(name):
    G = nx.karate_club_graph()
    assert_same(name, G, weight="absent")


NEGATIVE_CYCLES = {
    "directed cycle": (nx.DiGraph, [(0, 1, 1.0), (1, 2, -3.0), (2, 0, 1.0)]),
    "undirected edge": (nx.Graph, [(0, 1, 1.0), (1, 2, -3.0)]),
    "directed self-loop": (nx.DiGraph, [(0, 1, 1.0), (1, 0, 1.0), (1, 1, -1.0)]),
    "undirected self-loop": (nx.Graph, [(0, 1, 1.0), (1, 1, -1.0)]),
}


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
@pytest.mark.parametrize("shape", sorted(NEGATIVE_CYCLES))
def test_a_negative_cycle_raises_what_networkx_raises(name, shape):
    cls, edges = NEGATIVE_CYCLES[shape]
    G = cls()
    G.add_weighted_edges_from(edges, weight="cost")
    expected = raised(name, G, weight="cost")
    assert expected[0] is ValueError
    assert raised(name, G, weight="cost", backend="graphblas") == expected


def with_isolated_node():
    G = nx.path_graph(4)
    G.add_node(9)
    return G


DISCONNECTED = {
    "two pieces": lambda: nx.Graph([(1, 2), (3, 4)]),
    "an isolated node": with_isolated_node,
    "weakly connected": lambda: nx.DiGraph([(1, 2), (1, 3)]),
    "reaches all, not reached": lambda: nx.DiGraph([(0, 1), (1, 2), (2, 1)]),
}


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
@pytest.mark.parametrize("shape", sorted(DISCONNECTED))
@pytest.mark.parametrize("usebounds", [False, True])
def test_a_graph_in_pieces_raises_what_networkx_raises(name, shape, usebounds):
    G = DISCONNECTED[shape]()
    kwargs = {} if name == "eccentricity" else {"usebounds": usebounds}
    expected = raised(name, G, **kwargs)
    assert expected[0] is nx.NetworkXError
    assert raised(name, G, backend="graphblas", **kwargs) == expected


def _either_error(G, usebounds):
    """NetworkX's two errors for a graph with a negative cycle that is also in pieces."""
    if usebounds is True and not G.is_directed():
        pieces = "Cannot compute metric because graph is not connected."
    elif G.is_directed():
        pieces = "Found infinite path length because the digraph is not strongly connected"
    else:
        pieces = "Found infinite path length because the graph is not connected"
    cycle = str(ValueError("Contradictory paths found:", "negative weights?"))
    return {(ValueError, cycle), (nx.NetworkXError, pieces)}


@pytest.mark.parametrize(
    ("name", "usebounds"),
    [("eccentricity", None)] + [(name, u) for name in FROM_ECCENTRICITY for u in (False, True, 1)],
)
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("cost", [1.0, 1], ids=["float", "integer"])
@pytest.mark.parametrize("budget", [None, 1], ids=["one batch", "one source a batch"])
def test_a_negative_cycle_in_a_graph_in_pieces_raises_either_error(
    name, usebounds, cls, cost, budget, monkeypatch
):
    """Both of NetworkX's errors are right here; which it raises follows its walk order.

    NetworkX walks from one node at a time and raises at the first that misses a node or meets
    the cycle. Its bounded search (`usebounds is True`, undirected) starts at a node of greatest
    degree, here node 3, which meets the cycle; otherwise node 0 starts and misses nodes.
    """
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    if budget is not None:
        monkeypatch.setattr(_distance_batches, "_BATCH_BUDGET", budget)
    G = cls()
    G.add_weighted_edges_from([(0, 1, cost), (2, 3, -cost), (3, 4, 2 * cost)], weight="cost")
    if cls is nx.DiGraph:
        G.add_edge(3, 2, cost=-cost)
    kwargs = {"weight": "cost"} if usebounds is None else {"weight": "cost", "usebounds": usebounds}
    either = _either_error(G, usebounds)
    assert raised(name, G, **kwargs) in either
    assert raised(name, G, backend="graphblas", **kwargs) in either


@pytest.mark.parametrize("name", FROM_ECCENTRICITY)
@pytest.mark.parametrize("shape", sorted(GRAPHS))
@pytest.mark.parametrize("weights", [None, (1.0, 2.0, 3.5, 0.5), (1, 3, 0, 2)])
def test_usebounds_gives_networkx_answer(name, shape, weights):
    G = GRAPHS[shape]()
    if weights is None:
        assert_same(name, G, usebounds=True)
    else:
        assert_same(name, weighted(G, weights), weight="cost", usebounds=True)


def random_connected(seed, prob, max_weight):
    """NetworkX's own recipe for `usebounds`: a random tree composed with a gnp graph."""
    G = nx.compose(nx.random_labeled_tree(40, seed=seed), nx.erdos_renyi_graph(40, prob, seed=seed))
    if max_weight is not None:
        weights = np.random.default_rng(seed).integers(0, max_weight + 1, G.number_of_edges())
        for (u, v), w in zip(G.edges, weights.tolist(), strict=True):
            G[u][v]["w"] = w
    return G


@pytest.mark.parametrize("name", FROM_ECCENTRICITY)
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("prob", [0.0, 0.05, 0.2])
@pytest.mark.parametrize("max_weight", [None, 0, 1, 5, 1000])
def test_usebounds_finds_what_walking_from_every_node_finds(name, seed, prob, max_weight):
    G = random_connected(seed, prob, max_weight)
    weight = None if max_weight is None else "w"
    expected = typed(answer(name, G, weight=weight))
    assert typed(answer(name, G, weight=weight, usebounds=True, backend="graphblas")) == expected


@pytest.mark.parametrize("name", FROM_ECCENTRICITY)
def test_usebounds_walks_from_fewer_nodes_where_the_bounds_hold(name, monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    rows = []
    real = _distance_batches.bellman_ford_path_lengths

    def spy(G, nodes=None, **kwargs):
        rows.append(len(G) if nodes is None else len(nodes))
        return real(G, nodes, **kwargs)

    monkeypatch.setattr(_distance_batches, "bellman_ford_path_lengths", spy)
    path = nx.path_graph(200)
    for G, kwargs, walked in [
        (path, {"usebounds": True}, range(1, 20)),
        (path, {}, [200]),
        (weighted(path, (3, 1)), {"weight": "cost", "usebounds": True}, range(1, 20)),
        # Float lengths, whose rounding the bounds do not allow for, and a directed graph.
        (weighted(path, (0.5, 1.5)), {"weight": "cost", "usebounds": True}, [200]),
        (nx.cycle_graph(200, create_using=nx.DiGraph), {"usebounds": True}, [200]),
    ]:
        rows.clear()
        assert typed(answer(name, G, backend="graphblas", **kwargs)) == typed(
            answer(name, G, **kwargs)
        )
        assert sum(rows) in walked


@pytest.mark.parametrize("name", FROM_ECCENTRICITY)
def test_usebounds_in_batches_of_one_source(name, monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    monkeypatch.setattr(_distance_batches, "_BATCH_BUDGET", 1)
    G = nx.karate_club_graph()
    assert_same(name, G, usebounds=True)
    assert_same(name, G, weight="weight", usebounds=True)


def test_a_later_batch_that_misses_a_node_raises(monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    monkeypatch.setattr(_distance_batches, "_BATCH_BUDGET", 1)
    G = DISCONNECTED["reaches all, not reached"]()
    # Node 0 reaches every node; 1, in the second batch, does not reach 0.
    assert nx.eccentricity(G, v=[0], backend="graphblas") == {0: 2}
    assert raised("eccentricity", G, backend="graphblas") == raised("eccentricity", G)


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
@WEIGHTS
def test_batches_of_one_source_give_the_same_answer(name, weight, monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    G = weighted(nx.karate_club_graph())
    whole = answer(name, G, weight=weight, backend="graphblas")
    monkeypatch.setattr(_distance_batches, "_BATCH_BUDGET", 1)
    assert _distance_batches._batch_size(len(G)) == 1
    assert typed(answer(name, G.copy(), weight=weight, backend="graphblas")) == typed(whole)


# `v` picks the nodes by NetworkX's `nbunch_iter` rules; a node of `G` gets its value alone.
BUNCHES = pytest.mark.parametrize(
    "v",
    [[3, 1], 2, [], [3, 3, 1], ["absent", 0], ["absent"], "absent", (0, 1), None],
    ids=[
        "list",
        "one node",
        "empty",
        "repeated",
        "one absent",
        "only absent",
        "a string",
        "a tuple",
        "None",
    ],
)


@BUNCHES
def test_v_selects_the_nodes_networkx_selects(v):
    G = nx.path_graph(5)
    assert typed(nx.eccentricity(G, v=v, backend="graphblas")) == typed(nx.eccentricity(G, v=v))


def test_a_tuple_node_is_one_node():
    G = nx.grid_2d_graph(3, 3)
    assert nx.eccentricity(G, v=(1, 1), backend="graphblas") == nx.eccentricity(G, v=(1, 1)) == 2


def test_v_needs_only_its_own_nodes_to_reach_every_node():
    G = DISCONNECTED["reaches all, not reached"]()
    assert nx.eccentricity(G, v=0, backend="graphblas") == nx.eccentricity(G, v=0) == 2
    assert raised("eccentricity", G, v=[0, 1], backend="graphblas") == raised(
        "eccentricity", G, v=[0, 1]
    )


@pytest.mark.parametrize("bad", [3.5, [[0]]], ids=["a number", "an unhashable member"])
def test_v_refuses_what_networkx_refuses(bad):
    G = nx.path_graph(4)
    expected = raised("eccentricity", G, v=bad)
    assert expected[0] is nx.NetworkXError
    assert raised("eccentricity", G, v=bad, backend="graphblas") == expected


def test_one_node_is_one_traversal_and_a_repeated_one_too(monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    rows = []
    real = _distance_batches.bellman_ford_path_lengths

    def spy(G, nodes=None, **kwargs):
        rows.append(len(G) if nodes is None else len(nodes))
        return real(G, nodes, **kwargs)

    monkeypatch.setattr(_distance_batches, "bellman_ford_path_lengths", spy)
    G = nx.karate_club_graph()
    nx.eccentricity(G, v=0, backend="graphblas")
    assert rows == [1]
    nx.eccentricity(G, v=[0, 0, "absent"], backend="graphblas")
    assert rows == [1, 1]


@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_ids_not_in_node_order_give_the_same_values(cls):
    # Iteration order c, a, d, b; the path a - b - c - d by id.
    A = Matrix.from_coo([0, 1, 2, 1, 2, 3], [1, 2, 3, 0, 1, 2], True, nrows=4, ncols=4)
    G = cls(A, key_to_id={"c": 2, "a": 0, "d": 3, "b": 1})
    assert nx.eccentricity(G) == {"a": 3, "b": 2, "c": 2, "d": 3}
    assert sorted(nx.center(G)) == ["b", "c"]
    assert sorted(nx.periphery(G)) == ["a", "d"]


# `e`, NetworkX's precomputed eccentricities, is read as NetworkX reads it, by its own order.
@pytest.mark.parametrize("name", FROM_ECCENTRICITY)
@pytest.mark.parametrize(
    "e",
    [{3: 2, 0: 3, 1: 2, 2: 3}, {"elsewhere": 5, 0: 1}, {0: 2.5, 1: 2}],
    ids=["by its own order", "a key the graph lacks", "mixed types"],
)
def test_e_is_read_as_networkx_reads_it(name, e):
    G = nx.Graph([(1, 2), (3, 4)])  # in pieces: `e` stands in for the graph
    assert typed(answer(name, G, e=e, backend="graphblas")) == typed(answer(name, G, e=e))


@pytest.mark.parametrize("name", FROM_ECCENTRICITY)
def test_an_empty_e_raises_what_networkx_raises(name):
    G = nx.path_graph(3)
    assert raised(name, G, e={}, backend="graphblas") == raised(name, G, e={})


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_the_null_graph_is_declined(name, cls):
    """NetworkX answers it differently from one release to the next, and with `usebounds`."""
    G = cls()
    reason = Dispatcher.can_run(name, (G,), {})
    assert isinstance(reason, str)
    assert isinstance(Dispatcher.can_run(name, (ga.Graph.from_networkx(G),), {}), str)
    assert Dispatcher.can_run(name, (nx.empty_graph(1, create_using=cls),), {}) is True
    with pytest.raises(NotImplementedError, match="null graph") as info:
        getattr(nxapi, name)(G)
    assert str(info.value) == reason


def test_eccentricity_declines_a_precomputed_sp():
    G = nx.path_graph(4)
    sp = dict(nx.shortest_path_length(G))
    reason = Dispatcher.can_run("eccentricity", (G,), {"sp": sp})
    assert isinstance(reason, str)
    assert isinstance(Dispatcher.can_run("eccentricity", (G, None, sp), {}), str)
    assert Dispatcher.can_run("eccentricity", (G,), {"sp": None}) is True
    with pytest.raises(NotImplementedError) as info:
        nxapi.eccentricity(G, sp=sp)
    assert str(info.value) == reason


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
def test_a_weight_that_is_not_an_attribute_name_is_declined(name):
    G = weighted(nx.path_graph(4))
    assert isinstance(Dispatcher.can_run(name, (G,), {"weight": lambda u, v, d: 2}), str)
    assert Dispatcher.can_run(name, (G,), {"weight": "cost"}) is True


# harmonic_diameter and average_shortest_path_length sum lengths, in another order than
# NetworkX's when they are floats.
def assert_close(got, expected, rtol=1e-12):
    assert type(got) is type(expected)
    if isinstance(expected, float) and math.isnan(expected):
        assert math.isnan(got)
    else:
        assert got == pytest.approx(expected, rel=rtol)


HARMONIC_GRAPHS = {
    **GRAPHS,
    **{f"in pieces: {shape}": make for shape, make in DISCONNECTED.items()},
    "null": nx.Graph,
    "directed null": nx.DiGraph,
    "nodes without edges": lambda: nx.empty_graph(3),
}


@pytest.mark.parametrize("shape", sorted(HARMONIC_GRAPHS))
@WEIGHTS
def test_harmonic_diameter_matches_networkx(shape, weight):
    G = HARMONIC_GRAPHS[shape]()
    G = G if weight is None else weighted(G)
    expected = nx.harmonic_diameter(G, weight=weight)
    assert_close(nx.harmonic_diameter(G, weight=weight, backend="graphblas"), expected)


@pytest.mark.parametrize("cost", [-1.0, 0.0], ids=["negative", "zero"])
def test_harmonic_diameter_skips_only_a_length_of_zero(cost):
    G = nx.DiGraph([(0, 1, {"cost": cost}), (1, 2, {"cost": 2.0}), (2, 0, {"cost": 1.0})])
    expected = nx.harmonic_diameter(G, weight="cost")
    assert_close(nx.harmonic_diameter(G, weight="cost", backend="graphblas"), expected)


@pytest.mark.parametrize("shape", sorted(NEGATIVE_CYCLES))
def test_harmonic_diameter_on_a_negative_cycle_raises_what_networkx_raises(shape):
    cls, edges = NEGATIVE_CYCLES[shape]
    G = cls()
    G.add_weighted_edges_from(edges, weight="cost")
    expected = raised("harmonic_diameter", G, weight="cost")
    assert raised("harmonic_diameter", G, weight="cost", backend="graphblas") == expected


def test_harmonic_diameter_declines_a_precomputed_sp():
    G = nx.path_graph(4)
    sp = dict(nx.shortest_path_length(G))
    reason = Dispatcher.can_run("harmonic_diameter", (G,), {"sp": sp})
    assert isinstance(reason, str)
    assert isinstance(Dispatcher.can_run("harmonic_diameter", (G, sp), {}), str)
    assert Dispatcher.can_run("harmonic_diameter", (G,), {"sp": None}) is True
    with pytest.raises(NotImplementedError) as info:
        nxapi.harmonic_diameter(G, sp=sp)
    assert str(info.value) == reason


# average_shortest_path_length: `method` picks NetworkX's walk, and `weight` is read unless the
# method is "unweighted".
METHODS = pytest.mark.parametrize(
    ("weight", "method"),
    [
        (None, None),
        (None, "dijkstra"),
        (None, "bellman-ford"),
        ("cost", None),
        ("cost", "dijkstra"),
        ("cost", "bellman-ford"),
        ("cost", "unweighted"),
    ],
)


@pytest.mark.parametrize("shape", sorted(GRAPHS))
@METHODS
def test_average_matches_networkx(shape, weight, method):
    G = weighted(GRAPHS[shape]())
    expected = nx.average_shortest_path_length(G, weight=weight, method=method)
    got = nx.average_shortest_path_length(G, weight=weight, method=method, backend="graphblas")
    assert_close(got, expected)


def test_average_with_unweighted_method_ignores_the_weight():
    G = weighted(nx.karate_club_graph())
    kwargs = {"weight": "cost", "method": "unweighted"}
    got = nx.average_shortest_path_length(G, **kwargs, backend="graphblas")
    assert got == nx.average_shortest_path_length(G)
    assert got != nx.average_shortest_path_length(G, weight="cost")


def test_average_of_a_negative_edge_without_a_negative_cycle():
    G = nx.DiGraph([(0, 1, {"cost": -1.0}), (1, 2, {"cost": 3.0}), (2, 0, {"cost": 1.0})])
    for method in ["dijkstra", "bellman-ford"]:
        expected = nx.average_shortest_path_length(G, weight="cost", method=method)
        got = nx.average_shortest_path_length(G, weight="cost", method=method, backend="graphblas")
        assert_close(got, expected)


@pytest.mark.parametrize("shape", sorted(NEGATIVE_CYCLES))
@pytest.mark.parametrize("method", [None, "dijkstra", "bellman-ford"])
def test_average_on_a_negative_cycle_raises_what_networkx_raises(shape, method):
    cls, edges = NEGATIVE_CYCLES[shape]
    G = cls()
    G.add_weighted_edges_from(edges, weight="cost")
    kwargs = {"weight": "cost", "method": method}
    expected = raised("average_shortest_path_length", G, **kwargs)
    assert raised("average_shortest_path_length", G, backend="graphblas", **kwargs) == expected


@pytest.mark.parametrize("shape", [*sorted(DISCONNECTED), "negative cycle and an isolated node"])
def test_average_in_pieces_raises_what_networkx_raises(shape):
    if shape in DISCONNECTED:
        G = DISCONNECTED[shape]()
    else:
        # NetworkX checks that every node reaches every node before it finds a length.
        cls, edges = NEGATIVE_CYCLES["directed cycle"]
        G = cls()
        G.add_weighted_edges_from(edges, weight="cost")
        G.add_node(9)
    expected = raised("average_shortest_path_length", G, weight="cost")
    assert expected[0] is nx.NetworkXError
    assert raised("average_shortest_path_length", G, weight="cost", backend="graphblas") == expected


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_average_of_the_null_graph_and_of_one_node(cls):
    G = cls()
    expected = raised("average_shortest_path_length", G)
    assert expected[0] is nx.NetworkXPointlessConcept
    assert raised("average_shortest_path_length", G, backend="graphblas") == expected
    for G in [nx.empty_graph(1, create_using=cls), cls([(0, 0)])]:
        assert typed(nx.average_shortest_path_length(G, backend="graphblas")) == ("int", 0)


@pytest.mark.parametrize("mixed", [False, True], ids=["one weight", "two weights"])
def test_average_adds_integer_lengths_in_floats(mixed):
    """A 100-node path of weights near 2**50 has lengths that fit and a total that does not."""
    G = nx.path_graph(100)
    for u, v in G.edges:
        G[u][v]["weight"] = 2**50 + (mixed and u % 2)
    got = nx.average_shortest_path_length(G, weight="weight", backend="graphblas")
    assert got == pytest.approx(nx.average_shortest_path_length(G, weight="weight"), rel=1e-12)


@pytest.mark.parametrize("name", ["average_shortest_path_length", "harmonic_diameter"])
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_integer_lengths_that_could_pass_2_63_are_added_in_floats(name, cls):
    """The answers are floats, so they are found in floats rather than raise: 4 x 2**62 is 2**64.

    The directed path is closed into a cycle, so that every node reaches every node.
    """

    def G():
        H = nx.path_graph(5, create_using=cls)
        if cls is nx.DiGraph:
            H.add_edge(4, 0)
        for i, (u, v) in enumerate(H.edges):
            H[u][v]["weight"] = (2**62, 2**61 + 1)[i % 2]
        return H

    func = getattr(nx, name)
    got = func(G(), weight="weight", backend="graphblas")
    assert got == pytest.approx(func(G(), weight="weight"), rel=1e-12)


@pytest.mark.parametrize("method", ["floyd-warshall", "floyd-warshall-numpy", "SPAM"])
def test_average_leaves_other_methods_to_networkx(method):
    G = weighted(nx.path_graph(4))
    reason = Dispatcher.can_run("average_shortest_path_length", (G,), {"method": method})
    assert isinstance(reason, str)
    assert reason == Dispatcher.can_run("average_shortest_path_length", (G, "cost", method), {})
    with pytest.raises(NotImplementedError) as info:
        nxapi.average_shortest_path_length(G, "cost", method)
    assert str(info.value) == reason
    for served in [None, "unweighted", "dijkstra", "bellman-ford"]:
        assert Dispatcher.can_run("average_shortest_path_length", (G,), {"method": served}) is True


@pytest.mark.parametrize("name", ["average_shortest_path_length", "harmonic_diameter"])
@WEIGHTS
def test_sums_in_batches_of_one_source_give_the_same_answer(name, weight, monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    G = weighted(nx.karate_club_graph())
    whole = answer(name, G, weight=weight, backend="graphblas")
    monkeypatch.setattr(_distance_batches, "_BATCH_BUDGET", 1)
    assert_close(answer(name, G.copy(), weight=weight, backend="graphblas"), whole)
