"""The distance measures against NetworkX."""

import itertools
import math

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.interface import Dispatcher
from graphblas_algorithms.tests._approx import approx
from graphblas_algorithms.tests._graphs import native, with_weights

ECCENTRICITY_NAMES = ["center", "diameter", "eccentricity", "periphery", "radius"]
FROM_ECCENTRICITY = ["center", "diameter", "periphery", "radius"]


def typed(value):
    """`value` with each scalar's type beside it."""
    if isinstance(value, dict):
        return {key: (type(val).__name__, val) for key, val in value.items()}
    if isinstance(value, list):
        return value
    return type(value).__name__, value


def answer(name, G, **kwargs):
    return getattr(nx, name)(G, **kwargs)


def assert_same(name, G, **kwargs):
    got = typed(answer(name, G, backend="graphblas", **kwargs))
    assert got == approx(typed(answer(name, G, **kwargs)))


def raised(name, G, **kwargs):
    with pytest.raises((nx.NetworkXException, ValueError)) as info:
        answer(name, G, **kwargs)
    return type(info.value), str(info.value)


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
    assert_same(name, G if weight is None else with_weights(G), weight=weight)


@pytest.mark.parametrize("shape", sorted(DIRECTED))
@WEIGHTS
def test_directed_reads_the_paths_out_of_a_node(shape, weight):
    G = DIRECTED[shape]()
    G = G if weight is None else with_weights(G)
    truth = nx.eccentricity(G, weight=weight)
    assert truth != nx.eccentricity(G.reverse(), weight=weight), "the orientations agree here"
    assert nx.eccentricity(G, weight=weight, backend="graphblas") == truth


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
@pytest.mark.parametrize(
    "weights", [(1, 2, 3, 4), (0, 2, 0, 1)], ids=["integer weights", "zero weights"]
)
def test_integer_weights(name, weights):
    assert_same(name, with_weights(nx.karate_club_graph(), weights), weight="cost")


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
def test_an_edge_without_the_attribute_has_length_one(name):
    G = nx.Graph([(0, 1, {"cost": 4}), (1, 2), (2, 3, {"cost": 2}), (3, 0)])
    assert answer(name, G, weight="cost", backend="graphblas") == answer(name, G, weight="cost")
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
    assert raised(name, G, **kwargs)[0] is nx.NetworkXError
    # NetworkX's bounded search words it differently; this backend has one message.
    assert raised(name, G, backend="graphblas", **kwargs) == raised(name, G)


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("cost", [1.0, 1], ids=["float", "integer"])
def test_a_graph_in_pieces_with_a_negative_cycle_raises(name, cls, cost):
    """Either error is right, and which comes first depends on the order of the walks."""
    G = cls()
    G.add_weighted_edges_from([(0, 1, cost), (2, 3, -cost), (3, 2, -cost)], weight="cost")
    with pytest.raises((nx.NetworkXError, ValueError)):
        answer(name, G, weight="cost", backend="graphblas")


def random_connected(seed, prob, max_weight):
    """A random tree composed with a gnp graph, as NetworkX tests `usebounds`."""
    G = nx.compose(nx.random_labeled_tree(40, seed=seed), nx.erdos_renyi_graph(40, prob, seed=seed))
    if max_weight is not None:
        weights = np.random.default_rng(seed).integers(0, max_weight + 1, G.number_of_edges())
        for (u, v), w in zip(G.edges, weights.tolist(), strict=True):
            G[u][v]["w"] = w
    return G


@pytest.mark.parametrize("name", FROM_ECCENTRICITY)
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("prob", [0.0, 0.05, 0.2])
@pytest.mark.parametrize("max_weight", [None, 0, 1, 5, 1000])
def test_the_bounded_search_finds_what_walking_from_every_node_finds(name, seed, prob, max_weight):
    G = random_connected(seed, prob, max_weight)
    weight = None if max_weight is None else "w"
    expected = typed(answer(name, G, weight=weight))
    assert typed(answer(name, G, weight=weight, backend="graphblas")) == expected


@pytest.mark.parametrize("name", FROM_ECCENTRICITY)
def test_fewer_nodes_are_walked_from_where_the_bounds_hold(name, monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    rows = []
    real = _distance_batches.bellman_ford_path_lengths

    def spy(G, nodes=None, **kwargs):
        rows.append(len(G) if nodes is None else len(nodes))
        return real(G, nodes, **kwargs)

    monkeypatch.setattr(_distance_batches, "bellman_ford_path_lengths", spy)
    path = nx.path_graph(200)
    for G, kwargs, walked in [
        (path, {}, range(1, 20)),
        (path, {"usebounds": True}, range(1, 20)),
        (with_weights(path, (3, 1)), {"weight": "cost"}, range(1, 20)),
        (with_weights(path, (0.5, 1.5)), {"weight": "cost"}, range(1, 20)),
        (nx.cycle_graph(200, create_using=nx.DiGraph), {}, [200]),
    ]:
        rows.clear()
        assert typed(answer(name, G, backend="graphblas", **kwargs)) == typed(
            answer(name, G, **kwargs)
        )
        assert sum(rows) in walked


def test_a_later_batch_that_misses_a_node_raises(monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    monkeypatch.setattr(_distance_batches, "_PAIRS_PER_BATCH", 1)
    G = DISCONNECTED["reaches all, not reached"]()
    # Node 0 reaches every node; 1, in the second batch, does not reach 0.
    assert nx.eccentricity(G, v=[0], backend="graphblas") == {0: 2}
    assert raised("eccentricity", G, backend="graphblas") == raised("eccentricity", G)


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
@WEIGHTS
def test_batches_of_one_source_give_the_same_answer(name, weight, monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    G = with_weights(nx.karate_club_graph())
    whole = answer(name, G, weight=weight, backend="graphblas")
    monkeypatch.setattr(_distance_batches, "_PAIRS_PER_BATCH", 1)
    assert _distance_batches.batch_size(len(G)) == 1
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
@pytest.mark.parametrize("cls", [ga.Graph, ga.DiGraph])
def test_the_null_graph_raises(name, cls):
    """As in NetworkX 3.7; 3.6 gave an empty dict or a ValueError."""
    with pytest.raises(nx.NetworkXPointlessConcept, match="null graph"):
        answer(name, cls())


SP_NAMES = ["eccentricity", "harmonic_diameter"]


@pytest.mark.parametrize("name", SP_NAMES)
@pytest.mark.parametrize("shape", ["undirected karate", "directed chorded cycle"])
def test_precomputed_lengths_are_read(name, shape):
    G = with_weights(GRAPHS[shape]())
    sp = dict(nx.all_pairs_dijkstra_path_length(G, weight="cost"))
    expected = answer(name, G, sp=sp)
    assert expected != answer(name, G)
    assert answer(name, G, sp=sp, backend="graphblas") == pytest.approx(expected)


@pytest.mark.parametrize("name", SP_NAMES)
def test_precomputed_lengths_that_are_not_a_dict_raise(name):
    G = nx.path_graph(4)
    sp = nx.all_pairs_shortest_path_length(G)  # an iterator
    assert raised(name, G, sp=sp, backend="graphblas") == raised(name, G, sp=sp)


def test_precomputed_lengths_that_miss_a_node_raise():
    G = DISCONNECTED["two pieces"]()
    sp = dict(nx.all_pairs_shortest_path_length(G))
    assert raised("eccentricity", G, sp=sp, backend="graphblas") == raised("eccentricity", G, sp=sp)


@pytest.mark.parametrize("name", ECCENTRICITY_NAMES)
def test_a_weight_that_is_not_an_attribute_name_is_declined(name):
    G = with_weights(nx.path_graph(4))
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
    G = G if weight is None else with_weights(G)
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
        ("cost", "floyd-warshall"),
        ("cost", "floyd-warshall-numpy"),
    ],
)


@pytest.mark.parametrize("shape", sorted(GRAPHS))
@METHODS
def test_average_matches_networkx(shape, weight, method):
    G = with_weights(GRAPHS[shape]())
    expected = nx.average_shortest_path_length(G, weight=weight, method=method)
    got = nx.average_shortest_path_length(G, weight=weight, method=method, backend="graphblas")
    assert_close(got, expected)


def test_average_with_unweighted_method_ignores_the_weight():
    G = with_weights(nx.karate_club_graph())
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
    error, text = raised("average_shortest_path_length", G, **kwargs)
    got, ours = raised("average_shortest_path_length", G, backend="graphblas", **kwargs)
    assert got is error
    assert ours.startswith(text)  # and then says where the cycle is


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


def test_average_refuses_an_unknown_method():
    G = nx.path_graph(4)
    assert raised("average_shortest_path_length", G, method="SPAM", backend="graphblas") == raised(
        "average_shortest_path_length", G, method="SPAM"
    )


@pytest.mark.parametrize("name", ["average_shortest_path_length", "harmonic_diameter"])
@WEIGHTS
def test_sums_in_batches_of_one_source_give_the_same_answer(name, weight, monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    G = with_weights(nx.karate_club_graph())
    whole = answer(name, G, weight=weight, backend="graphblas")
    monkeypatch.setattr(_distance_batches, "_PAIRS_PER_BATCH", 1)
    assert_close(answer(name, G.copy(), weight=weight, backend="graphblas"), whole)


def _resistors():
    G = nx.gnp_random_graph(25, 0.12, seed=2)
    G = nx.relabel_nodes(G.subgraph(max(nx.connected_components(G), key=len)), str).copy()
    for i, (_, _, data) in enumerate(G.edges(data=True)):
        data["ohm"] = i % 5 + 0.5
    G.add_edge("0", "0", ohm=3.0)
    return G


def _flat(result):
    """A number, a dict of numbers or a dict of those as one dict, which `pytest.approx` takes."""
    if not hasattr(result, "items"):
        return {None: result}
    return {(key, k): x for key, val in result.items() for k, x in _flat(val).items()}


@pytest.mark.parametrize("weight", [None, "ohm", "other"])
@pytest.mark.parametrize("invert_weight", [True, False])
def test_resistance_distance(weight, invert_weight):
    G = _resistors()
    for _, _, data in G.edges(data=True):
        data["other"] = 1
    a, b = list(G)[2:4]
    H = ga.Graph.from_networkx(G, weight="ohm")
    for args in [(a, b), (a, a), (a, None), (None, b), (None, None)]:
        expected = nx.resistance_distance.orig_func(G, *args, weight, invert_weight)
        for graph in (G, H):
            result = nx.resistance_distance(
                graph, *args, weight, invert_weight, backend="graphblas"
            )
            assert type(result) is type(expected)
            assert _flat(result) == pytest.approx(_flat(expected), abs=1e-10)


def test_resistance_distance_of_weights_far_apart():
    """Rounding keeps the steps for one pair from converging, and NetworkX has an answer."""
    weights = np.random.default_rng(0).choice([1e-10, 1.0], 59).tolist()
    G = nx.Graph()
    G.add_weighted_edges_from((i, i + 1, w) for i, w in enumerate(weights))
    H = ga.Graph.from_networkx(G, weight="weight")
    for a, b in [(0, 59), (3, 40), (50, 7)]:
        result = nx.resistance_distance(H, a, b, weight="weight")
        assert type(result) is float
        assert result == pytest.approx(sum(weights[min(a, b) : max(a, b)]), rel=1e-2)


def test_resistance_distance_that_does_not_converge(monkeypatch):
    """Weights far apart can do that. More nodes than this do not fit the dense way out."""

    def fails(*args, max_iter, **kwargs):
        raise ga.exceptions.ConvergenceFailure(max_iter)

    monkeypatch.setattr(ga.algorithms, "effective_resistance", fails)
    G = ga.Graph.from_edges(np.zeros(10_000, int), np.arange(1, 10_001))
    with pytest.raises(nx.PowerIterationFailedConvergence):
        nx.resistance_distance(G, 0, 1)


def test_resistance_distance_errors():
    def both(G, *args, **kwargs):
        errors = []
        for backend in ("networkx", "graphblas"):
            with pytest.raises(Exception) as info:  # noqa: PT011
                nx.resistance_distance(G, *args, backend=backend, **kwargs)
            errors.append((info.type, str(info.value)))
        assert errors[0] == errors[1]

    both(nx.Graph())
    both(nx.Graph([(0, 1), (2, 3)]))
    both(nx.path_graph(3), 5, 0)
    both(nx.path_graph(3), 0, 5)
    both(nx.DiGraph([(0, 1)]))
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 0)])
    both(G, weight="weight")


@pytest.mark.parametrize("bad", [-2.0, float("inf"), float("nan"), 1 + 1j])
def test_resistance_distance_declines_what_is_no_resistance(bad):
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, bad), (0, 2, 1.0)])
    H = ga.Graph.from_networkx(G, weight="weight")
    for graph in (G, H):
        with pytest.raises(NotImplementedError):
            nx.resistance_distance(graph, 0, 1, weight="weight", backend="graphblas")
        assert nx.resistance_distance(graph, 0, 1, backend="graphblas") == approx(2 / 3)


@pytest.mark.parametrize("seed", range(10))
def test_kemeny_constant_and_effective_graph_resistance(seed):
    """With self-loops, and with weights that some edges lack."""
    G = nx.gnp_random_graph(12, 0.4, seed=seed)
    G.add_edges_from([(seed, seed), *nx.utils.pairwise(range(12))])
    for i, (_, _, data) in enumerate(G.edges(data=True)):
        data["ohm"] = 0.5 + i % 7
    H = native(G, weight="ohm")
    calls = [
        (nx.kemeny_constant, {}),
        (nx.effective_graph_resistance, {}),
        (nx.effective_graph_resistance, {"invert_weight": True}),
        (nx.effective_graph_resistance, {"invert_weight": False}),
    ]
    for (func, options), weight in itertools.product(calls, [None, "ohm"]):
        options = options | {"weight": weight}
        expected = func(G, **options, backend="networkx")
        for result in [func(H, **options), func(G, **options, backend="graphblas")]:
            assert type(result) is float
            assert result == approx(expected, rel=1e-9)
    G = G.copy()  # which has no conversion yet
    del G[0][1]["ohm"]
    expected = nx.kemeny_constant(G, weight="ohm", backend="networkx")
    assert nx.kemeny_constant(G, weight="ohm", backend="graphblas") == approx(expected)


@pytest.mark.parametrize("func", [nx.kemeny_constant, nx.effective_graph_resistance])
def test_kemeny_constant_and_effective_graph_resistance_errors(func):
    in_two = nx.Graph([(0, 1), (2, 3)])
    graphs = [nx.Graph(), nx.DiGraph([(0, 1)]), nx.DiGraph()]
    if func is nx.kemeny_constant:
        negative = nx.Graph([(0, 1, {"weight": 2}), (1, 2, {"weight": -1})])
        graphs += [in_two, negative]
    else:
        zero = nx.Graph([(0, 1, {"weight": 2}), (1, 1, {"weight": 0})])
        graphs.append(zero)
        assert func(native(in_two)) == func(in_two, backend="networkx") == np.inf
    for G in graphs:
        weight = "weight" if any(data for *_, data in G.edges(data=True)) else None
        with pytest.raises(Exception) as expected:  # noqa: PT011
            func(G, weight=weight, backend="networkx")
        with pytest.raises(expected.type) as info:
            func(native(G), weight=weight)
        assert str(info.value) == str(expected.value)


def test_an_edge_of_strength_0_is_as_no_edge():
    """If that leaves the graph in two, NetworkX has a number, which a bare call still gives."""
    in_two = nx.Graph([(0, 1, {"weight": 2}), (1, 2, {"weight": 0})])
    G = native(in_two)
    for graph, backend in [(G, None), (in_two, "graphblas")]:
        with pytest.raises(nx.NetworkXError, match="must be connected"):
            nx.kemeny_constant(graph, weight="weight", backend=backend)
    with nx.config.backend_priority(algos=["graphblas"]):
        assert nx.kemeny_constant(in_two, weight="weight") == approx(1.5)
        assert nx.kemeny_constant(in_two) == approx(1.5)  # ours, of a path of three nodes
    options = {"weight": "weight", "invert_weight": False}
    assert nx.effective_graph_resistance(G, **options) == np.inf
    G = native(nx.Graph([(0, 1, {"weight": 2}), (1, 2, {"weight": 0}), (0, 2, {"weight": 1})]))
    assert nx.effective_graph_resistance(G, **options) == approx(0.5 + 1 + 1.5)
    assert nx.kemeny_constant(G, weight="weight") == approx(1.5)  # of a path of three nodes


@pytest.mark.parametrize("seed", range(20))
def test_approximate_diameter(seed):
    """A bound of the diameter, which nothing more is true of: NetworkX's can be another."""
    G = nx.gnp_random_graph(12, 0.3, seed=seed, directed=seed % 2 == 1)
    G.add_weighted_edges_from((u, v, 1 + (u + v) % 7) for u, v in [*G.edges])
    H = native(G, weight="weight")
    try:
        greatest = nx.diameter(G)
    except nx.NetworkXError:
        with pytest.raises(nx.NetworkXError, match="onnected"):
            nx.approximation.diameter(H)
        with pytest.raises(ga.exceptions.NoPath):
            ga.approximate_diameter(H)
        return
    bound = nx.approximation.diameter(H, seed=seed)
    assert type(bound) is int
    assert greatest / 2 <= bound <= greatest
    assert nx.approximation.diameter(H, seed=seed) == bound
    for source in [None, 5]:
        assert ga.diameter(H) / 2 <= ga.approximate_diameter(H, source) <= ga.diameter(H)


def test_resistance_distance_with_a_conductance_of_0():
    """As without the edge. NetworkX has numbers even if that leaves the graph in two."""
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 2.0), (0, 2, 0.0), (2, 2, 0.0)])
    H = ga.Graph.from_networkx(G, weight="weight")
    kwargs = {"weight": "weight", "invert_weight": False}
    assert nx.resistance_distance(H, 0, 2, **kwargs) == approx(1.5)
    assert nx.resistance_distance(G, 0, 2, **kwargs, backend="networkx") == approx(1.5)
    G[0][1]["weight"] = 0.0
    with pytest.raises(nx.NetworkXError, match="connected"):
        nx.resistance_distance(ga.Graph.from_networkx(G, weight="weight"), **kwargs)
    with pytest.raises(NotImplementedError):
        nx.resistance_distance(G, **kwargs, backend="graphblas")
