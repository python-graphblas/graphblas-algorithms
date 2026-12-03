"""The centralities that sum shortest-path lengths, against NetworkX.

Both measure the paths into a node, so every directed case first checks that its graph's two
orientations give different answers: on a graph where they agree, a sum taken the wrong way
round would pass.
"""

import inspect

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

NAMES = {
    "closeness_centrality": nx.closeness_centrality,
    "harmonic_centrality": nx.harmonic_centrality,
}


def assert_matches(got, truth, rtol=1e-12):
    """The same keys, each value of NetworkX's type and close to its value."""
    got, truth = dict(got), dict(truth)
    assert got.keys() == truth.keys()
    assert {k: type(v) for k, v in got.items()} == {k: type(v) for k, v in truth.items()}
    scale = max((abs(v) for v in truth.values()), default=1.0) or 1.0
    # `not <=` so that a NaN, which `max` can skip, is a disagreement.
    off = {k: (got[k], truth[k]) for k in truth if not abs(got[k] - truth[k]) <= rtol * scale}
    assert not off, f"{off} in {got} against {truth}"


def maxdiff(a, b):
    return max(abs(a[k] - b[k]) for k in a)


def weighted(G, weights=(1.0, 2.0, 3.5, 0.5)):
    H = G.copy()
    for i, (_u, _v, data) in enumerate(H.edges(data=True)):
        data["cost"] = weights[i % len(weights)]
    return H


def asymmetric():
    return nx.DiGraph([("a", "b"), ("a", "c"), ("b", "c"), ("c", "d"), ("d", "a")])


def plus_node(G, node):
    G.add_node(node)
    return G


UNDIRECTED = {
    "path": lambda: nx.path_graph(4),
    "complete": lambda: nx.complete_graph(5),
    "karate": nx.karate_club_graph,
    "balanced tree": lambda: nx.balanced_tree(2, 3),
    "disconnected and isolated": lambda: plus_node(nx.Graph([(0, 1), (1, 2), (5, 6)]), 9),
    "self-loops": lambda: nx.Graph([(0, 1), (1, 2), (0, 0), (2, 2)]),
    "string labels": lambda: nx.Graph([("x", "y"), ("y", "z"), ("z", "w")]),
}
DIRECTED = {
    "asymmetric": asymmetric,
    "asymmetric with self-loops": lambda: nx.DiGraph([*asymmetric().edges, ("a", "a"), ("c", "c")]),
    "out star": lambda: nx.DiGraph([(0, 1), (0, 2), (0, 3)]),
    "diamond": lambda: nx.DiGraph([(0, 1), (1, 2), (2, 3), (0, 3), (3, 4)]),
    "disconnected and isolated": lambda: plus_node(nx.DiGraph([(0, 1), (1, 0), (5, 6)]), 9),
}
DISTANCES = pytest.mark.parametrize("distance", [None, "cost"], ids=["unweighted", "weighted"])


@pytest.mark.parametrize("name", sorted(NAMES))
@pytest.mark.parametrize("shape", sorted(UNDIRECTED))
@DISTANCES
def test_undirected_matches_networkx(name, shape, distance):
    G = UNDIRECTED[shape]()
    G = G if distance is None else weighted(G)
    func = NAMES[name]
    assert_matches(func(G, distance=distance, backend="graphblas"), func(G, distance=distance))


@pytest.mark.parametrize("name", sorted(NAMES))
@pytest.mark.parametrize("shape", sorted(DIRECTED))
@DISTANCES
def test_directed_sums_the_paths_into_a_node(name, shape, distance):
    G = DIRECTED[shape]()
    G = G if distance is None else weighted(G)
    func = NAMES[name]
    truth = func(G, distance=distance)
    other_way = func(G.reverse(), distance=distance)
    assert maxdiff(truth, other_way) > 1e-3, "this graph cannot tell the orientations apart"
    assert_matches(func(G, distance=distance, backend="graphblas"), truth)


@pytest.mark.parametrize("name", sorted(NAMES))
def test_integer_and_float_weights_agree(name):
    func = NAMES[name]
    ints = weighted(asymmetric(), weights=(1, 2, 3, 4))
    floats = weighted(asymmetric(), weights=(1.0, 2.0, 3.0, 4.0))
    got = func(ints, distance="cost", backend="graphblas")
    assert_matches(got, func(ints, distance="cost"))
    assert_matches(got, func(floats, distance="cost", backend="graphblas"))


# Integer weights whose lengths could pass 2**63: 4 x 2**62 is 2**64.
HUGE = {
    "one weight": (nx.Graph, [2**62]),
    "two weights": (nx.Graph, [2**61, 2**61 + 1]),
    "directed": (nx.DiGraph, [2**61 + 1, 2**62]),
}


@pytest.mark.parametrize("name", sorted(NAMES))
@pytest.mark.parametrize("case", sorted(HUGE))
def test_integer_lengths_that_could_pass_2_63_are_added_in_floats(name, case):
    """The answer is a float, so the lengths are added in floats rather than raise."""
    cls, weights = HUGE[case]

    def G():
        H = nx.path_graph(5, create_using=cls)
        for i, (_u, _v, data) in enumerate(H.edges(data=True)):
            data["cost"] = weights[i % len(weights)]
        return H

    func = NAMES[name]
    assert_matches(func(G(), distance="cost", backend="graphblas"), func(G(), distance="cost"))


def test_harmonic_from_the_targets_adds_integer_lengths_in_floats():
    """The walk from fewer targets than sources, against the edges, as the sweep does."""

    def G():
        return weighted(nx.path_graph(5, create_using=nx.DiGraph), weights=(2**62, 2**61 + 1))

    want = nx.harmonic_centrality(G(), nbunch=[4], distance="cost")
    assert_matches(nx.harmonic_centrality(G(), [4], distance="cost", backend="graphblas"), want)


@pytest.mark.parametrize("name", sorted(NAMES))
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_empty_single_node_and_isolated_nodes(name, cls):
    func = NAMES[name]
    G = cls()
    assert func(G, backend="graphblas") == {} == func(G)
    G.add_node("only")
    assert_matches(func(G, backend="graphblas"), func(G))
    G.add_edge("a", "b")
    assert_matches(func(G, backend="graphblas"), func(G))


@pytest.mark.parametrize("name", sorted(NAMES))
def test_a_self_loop_changes_nothing(name):
    func = NAMES[name]
    plain = nx.Graph([(0, 1), (1, 2)])
    looped = nx.Graph([(0, 1), (1, 2), (0, 0), (1, 1)])
    assert_matches(func(looped, backend="graphblas"), func(plain))


@pytest.mark.parametrize("name", sorted(NAMES))
@DISTANCES
def test_batches_of_one_source_give_the_same_answer(name, distance, monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    func = NAMES[name]
    G = weighted(nx.karate_club_graph())
    whole = func(G, distance=distance, backend="graphblas")
    monkeypatch.setattr(_distance_batches, "_BATCH_BUDGET", 1)
    assert _distance_batches._batch_size(len(G)) == 1
    assert_matches(func(G.copy(), distance=distance, backend="graphblas"), whole)


@pytest.mark.parametrize("name", sorted(NAMES))
@pytest.mark.parametrize("distance", [lambda u, v, d: 5, True], ids=["callable", "bool"])
def test_a_distance_that_is_not_an_attribute_name_is_declined(name, distance):
    """A matrix holds one attribute's numbers; NetworkX reads a bool as an attribute name."""
    G = weighted(nx.path_graph(4))
    assert isinstance(Dispatcher.can_run(name, (G,), {"distance": distance}), str)
    assert isinstance(Dispatcher.can_run(name, (G, None, distance), {}), str)
    assert Dispatcher.can_run(name, (G,), {"distance": "cost"}) is True


@pytest.mark.parametrize("name", sorted(NAMES))
@pytest.mark.parametrize("cls", [nx.DiGraph, nx.Graph], ids=["directed cycle", "undirected edge"])
def test_a_negative_cycle_is_left_to_networkx(name, cls):
    edges = [(0, 1, {"cost": 1.0}), (1, 2, {"cost": -3.0}), (2, 0, {"cost": 1.0})]
    G = cls(edges if cls is nx.DiGraph else edges[:2])
    with pytest.raises(ValueError, match="negative weights"):
        NAMES[name](G, distance="cost")
    with pytest.raises(NotImplementedError):
        NAMES[name](G, distance="cost", backend="graphblas")


@pytest.mark.parametrize("name", sorted(NAMES))
def test_the_result_is_a_dict_of_python_numbers(name):
    """NetworkX's `incremental_closeness_centrality` edits the dict it is handed."""
    got = NAMES[name](plus_node(nx.path_graph(3), 9), backend="graphblas")
    assert type(got) is dict
    assert not any(isinstance(value, np.generic) for value in got.values())
    got.pop(0)
    got["new"] = 1.0
    assert set(got) == {1, 2, 9, "new"}


# harmonic_centrality's selectors: `nbunch` picks the keys, `sources` the paths' first nodes.
BUNCHES = pytest.mark.parametrize(
    "bunch",
    [[0, 1], 2, [], [0, 0, 1], ["absent", 0], "absent", None],
    ids=["list", "one node", "empty", "repeated", "one absent", "a string", "None"],
)


@BUNCHES
def test_harmonic_nbunch_selects_the_nodes_networkx_selects(bunch):
    G = nx.path_graph(4)
    got = nx.harmonic_centrality(G, nbunch=bunch, backend="graphblas")
    assert_matches(got, nx.harmonic_centrality(G, nbunch=bunch))


@BUNCHES
def test_harmonic_sources_selects_the_nodes_networkx_selects(bunch):
    G = nx.path_graph(4)
    got = nx.harmonic_centrality(G, sources=bunch, backend="graphblas")
    assert_matches(got, nx.harmonic_centrality(G, sources=bunch))


@pytest.mark.parametrize("bad", [3.5, object()], ids=["a number", "not iterable"])
@pytest.mark.parametrize("selector", ["nbunch", "sources"])
def test_harmonic_refuses_a_bunch_networkx_refuses(selector, bad):
    G = nx.path_graph(4)
    with pytest.raises(nx.NetworkXError) as theirs:
        nx.harmonic_centrality(G, **{selector: bad})
    with pytest.raises(nx.NetworkXError) as ours:
        nx.harmonic_centrality(G, **{selector: bad}, backend="graphblas")
    assert str(ours.value) == str(theirs.value)


@pytest.mark.parametrize("graph", ["asymmetric", "karate"])
@DISTANCES
def test_harmonic_from_the_targets_agrees_with_the_sweep_from_the_sources(graph, distance):
    """Fewer targets than sources walks from the targets against the edges."""
    G = {"asymmetric": asymmetric, "karate": nx.karate_club_graph}[graph]()
    G = G if distance is None else weighted(G)
    nodes = list(G)
    whole = nx.harmonic_centrality(G, distance=distance, backend="graphblas")
    some_sources = {"sources": nodes[1:], "distance": distance}
    restricted = nx.harmonic_centrality(G, **some_sources, backend="graphblas")
    assert_matches(restricted, nx.harmonic_centrality(G, **some_sources))
    for u in nodes:
        one = nx.harmonic_centrality(G, nbunch=[u], distance=distance, backend="graphblas")
        assert one == pytest.approx({u: whole[u]}, rel=1e-12)
        one = nx.harmonic_centrality(G, nbunch=[u], **some_sources, backend="graphblas")
        assert one == pytest.approx({u: restricted[u]}, rel=1e-12)


def test_harmonic_of_one_node_is_one_traversal(monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    rows = []
    real = _distance_batches.bellman_ford_path_lengths

    def spy(G, nodes=None, **kwargs):
        rows.append(len(G) if nodes is None else len(nodes))
        return real(G, nodes, **kwargs)

    monkeypatch.setattr(_distance_batches, "bellman_ford_path_lengths", spy)
    G = nx.karate_club_graph()
    nx.harmonic_centrality(G, nbunch=[0], backend="graphblas")
    assert rows == [1]
    nx.harmonic_centrality(G, backend="graphblas")
    assert rows == [1, len(G)]


@pytest.mark.parametrize("cost", [-1.0, 0.0], ids=["negative", "zero"])
def test_harmonic_skips_only_a_length_of_zero(cost):
    """NetworkX skips `d == 0`, a source's own and one across a zero-weight edge."""
    G = nx.DiGraph([(0, 1, {"cost": cost}), (1, 2, {"cost": 2.0})])
    if cost < 0:
        with pytest.raises(NotImplementedError):
            nx.harmonic_centrality(G, distance="cost", backend="graphblas")
        return
    got = nx.harmonic_centrality(G, distance="cost", backend="graphblas")
    assert_matches(got, nx.harmonic_centrality(G, distance="cost"))
    assert (got[1] == 0) is (cost == 0)


# closeness_centrality's own parameters: `u`, `wf_improved` and `sp`.
WF = pytest.mark.parametrize("wf_improved", [True, False])


@pytest.mark.parametrize("shape", ["disconnected and isolated", "karate", "path"])
@DISTANCES
def test_closeness_without_wf_improved_matches_networkx(shape, distance):
    G = UNDIRECTED[shape]()
    G = G if distance is None else weighted(G)
    kwargs = {"wf_improved": False, "distance": distance}
    got = nx.closeness_centrality(G, **kwargs, backend="graphblas")
    assert_matches(got, nx.closeness_centrality(G, **kwargs))


@pytest.mark.parametrize(
    ("shape", "changes"), [("path", False), ("disconnected and isolated", True)]
)
def test_closeness_wf_improved_scales_only_a_graph_in_pieces(shape, changes):
    G = UNDIRECTED[shape]()
    scaled = nx.closeness_centrality(G, wf_improved=True, backend="graphblas")
    plain = nx.closeness_centrality(G.copy(), wf_improved=False, backend="graphblas")
    assert (maxdiff(scaled, plain) > 1e-3) is changes


@pytest.mark.parametrize(
    "make",
    [asymmetric, nx.karate_club_graph, DIRECTED["disconnected and isolated"]],
    ids=["asymmetric", "karate", "directed, disconnected and isolated"],
)
@WF
@DISTANCES
def test_closeness_of_one_node_agrees_with_the_sweep(make, wf_improved, distance):
    """`u` walks from `u` against the edges; the sweep walks from every node along them."""
    G = make()
    G = G if distance is None else weighted(G)
    kwargs = {"wf_improved": wf_improved, "distance": distance}
    whole = nx.closeness_centrality(G, **kwargs, backend="graphblas")
    for u in G:
        one = nx.closeness_centrality(G, u, **kwargs, backend="graphblas")
        assert type(one) is float
        assert one == pytest.approx(whole[u], rel=1e-12)
        assert one == pytest.approx(nx.closeness_centrality(G, u, **kwargs), rel=1e-12)


def test_closeness_of_one_node_is_one_traversal(monkeypatch):
    from graphblas_algorithms.algorithms.shortest_paths import _distance_batches

    rows = []
    real = _distance_batches.bellman_ford_path_lengths

    def spy(G, nodes=None, **kwargs):
        rows.append(len(G) if nodes is None else len(nodes))
        return real(G, nodes, **kwargs)

    monkeypatch.setattr(_distance_batches, "bellman_ford_path_lengths", spy)
    G = asymmetric()
    nx.closeness_centrality(G, "a", backend="graphblas")
    assert rows == [1]


@DISTANCES
@pytest.mark.parametrize("u", ["absent", [0]], ids=["absent", "unhashable"])
def test_closeness_of_an_absent_node_raises_what_networkx_raises(distance, u):
    """An unhashable `u` is not in G without `distance`, and a TypeError for Dijkstra with it."""
    G = weighted(nx.path_graph(4))
    error = nx.NodeNotFound if distance is None or u == "absent" else TypeError
    with pytest.raises(error) as theirs:
        nx.closeness_centrality(G, u, distance=distance)
    with pytest.raises(error) as ours:
        nx.closeness_centrality(G, u, distance=distance, backend="graphblas")
    if error is TypeError:  # Python's wording, which differs between a set and a hash
        assert "unhashable" in str(ours.value)
    else:
        assert str(ours.value) == str(theirs.value)


@pytest.mark.parametrize("u", [None, 0, 50], ids=["every node", "an end", "the middle"])
def test_closeness_adds_integer_lengths_in_floats(u):
    """The lengths into a node of a long path of weights 2**52 sum past 2**63."""
    G = nx.path_graph(100)
    nx.set_edge_attributes(G, 2**52, "cost")
    got = nx.closeness_centrality(G, u, distance="cost", backend="graphblas")
    want = nx.closeness_centrality(G, u, distance="cost")
    assert got == pytest.approx(want, rel=1e-12, abs=0)  # the scores are near 1e-17


@pytest.mark.parametrize("u", [0, 2, 4])
def test_closeness_of_one_node_adds_integer_lengths_in_floats(u):
    """Lengths that could pass 2**63 (4 x 2**62 is 2**64), on the walk from one node."""

    def G():
        return weighted(nx.path_graph(5), weights=(2**62, 2**61 + 1))

    got = nx.closeness_centrality(G(), u, distance="cost", backend="graphblas")
    want = nx.closeness_centrality(G(), u, distance="cost")
    assert got == pytest.approx(want, rel=1e-12, abs=0)


def test_closeness_with_a_negative_weight_is_left_to_networkx():
    """NetworkX scores 0 where the lengths sum to 0 or less, as node 1's do here."""
    G = nx.DiGraph([(0, 1, {"cost": -1.0}), (1, 2, {"cost": 2.0})])
    assert nx.closeness_centrality(G, distance="cost", wf_improved=False)[1] == 0.0
    with pytest.raises(NotImplementedError):
        nx.closeness_centrality(G, distance="cost", wf_improved=False, backend="graphblas")


@pytest.mark.skipif(
    "sp" not in inspect.signature(nx.closeness_centrality).parameters,
    reason="NetworkX before 3.7 has no `sp`",
)
def test_closeness_declines_a_precomputed_sp():
    G = nx.path_graph(4)
    sp = dict(nx.all_pairs_shortest_path_length(G))
    assert Dispatcher.can_run("closeness_centrality", (G,), {"sp": None}) is True
    assert isinstance(Dispatcher.can_run("closeness_centrality", (G,), {"sp": sp}), str)


def test_closeness_called_directly_refuses_sp():
    from graphblas_algorithms import nxapi

    with pytest.raises(NotImplementedError, match="sp"):
        nxapi.closeness_centrality(nx.path_graph(4), sp={})
