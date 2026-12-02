"""NaN, infinite and negative weights in the shortest-path names, as NetworkX walks them.

NetworkX's Bellman-Ford relaxes an edge only where the length through it is less than the length
its head has, which through a NaN or +inf weight it never is: such edges add nothing, and the
names here drop them. Its Dijkstra, behind eccentricity and the names like it, reads a NaN or a
negative weight in the order it pops its heap: those calls are left to NetworkX, as are
Floyd-Warshall's with a NaN or an infinite weight, and any with a -inf weight, as is a loop of
an undirected graph that may weigh -inf, as its conversion holds NaN for one. So are
Bellman-Ford's and Floyd-Warshall's with weights heavy enough that a sum of them may pass the
largest float, or, with a negative one, so far apart that a sum may lose one. Each case is
checked three ways: NetworkX itself, graphblas called by name, and NetworkX with
graphblas first in its priority.
"""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import pairwise

import networkx as nx
import numpy as np
import pytest
from networkx.utils.backends import _registered_algorithms

from graphblas_algorithms.interface import Dispatcher

NAN, INF = float("nan"), float("inf")


@contextmanager
def _first(kind):
    """Put graphblas first in NetworkX's `kind` priority, with `fallback_to_nx` off.

    NetworkX answers a call declined here on its own graphs all the same.
    """
    config = nx.config.backend_priority
    before = list(getattr(config, kind)) if kind in config else None
    fallback = nx.config.fallback_to_nx
    setattr(config, kind, ["graphblas"])
    nx.config.fallback_to_nx = False
    try:
        yield
    finally:
        if before is None:
            delattr(config, kind)
        else:
            setattr(config, kind, before)
        nx.config.fallback_to_nx = fallback


@pytest.fixture
def backend_priority():
    return _first


BELLMAN_FORD = [
    "single_source_bellman_ford_path_length",
    "all_pairs_bellman_ford_path_length",
    "bellman_ford_path_length",
    "bellman_ford_path",
    "negative_edge_cycle",
]
DIJKSTRA = [
    "eccentricity",
    "diameter",
    "radius",
    "center",
    "periphery",
    "harmonic_diameter",
    "closeness_centrality",
    "harmonic_centrality",
    "wiener_index",
    "schultz_index",
    "gutman_index",
    "hyper_wiener_index",
    "average_shortest_path_length",
    "ego_graph",
]
FLOYD_WARSHALL = [
    "floyd_warshall",
    "floyd_warshall_predecessor_and_distance",
    "floyd_warshall_numpy",
]
UNDIRECTED_ONLY = {"schultz_index", "gutman_index", "hyper_wiener_index"}


def call(name, G, backend=None):
    """`name` on `G` as a test calls it, with `weight` (or `distance`) naming "weight"."""
    kwargs = {} if backend is None else {"backend": backend}
    if name == "average_shortest_path_length bellman-ford":
        return _registered_algorithms["average_shortest_path_length"](
            G, weight="weight", method="bellman-ford", **kwargs
        )
    func = _registered_algorithms[name]
    last = list(G)[-1]
    if name == "single_source_bellman_ford_path_length":
        return func(G, 0, weight="weight", **kwargs)
    if name in {"bellman_ford_path_length", "bellman_ford_path"}:
        return func(G, 0, last, weight="weight", **kwargs)
    if name in {"closeness_centrality", "harmonic_centrality"}:
        return func(G, distance="weight", **kwargs)
    if name == "ego_graph":
        return func(G, 0, radius=2.5, distance="weight", **kwargs)
    return func(G, weight="weight", **kwargs)


def plain(value):
    """A result as dicts, lists and numbers, NaN as the string "nan" so that it equals itself."""
    value = Dispatcher.convert_to_nx(value)
    if isinstance(value, Iterator):
        value = list(value)
    if isinstance(value, nx.Graph):
        edges = [(u, v) if value.is_directed() else tuple(sorted((u, v))) for u, v in value.edges]
        return sorted(value.nodes), sorted(edges), sorted(map(repr, value.edges(data=True)))
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if hasattr(value, "items"):
        return {key: plain(val) for key, val in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return value


def outcome(name, G, mode, backend_priority=None, *, message=False):
    """("value", result) or ("raised", exception type), on a copy of `G`.

    ("declined", None) when graphblas, called by name, raises NotImplementedError. With
    `message`, a raised exception is ("raised", type, its str).
    """
    G = G.copy()
    try:
        if mode == "automatic":
            kind = "generators" if name == "ego_graph" else "algos"
            with backend_priority(kind):
                return "value", plain(call(name, G))
        return "value", plain(call(name, G, mode))
    except NotImplementedError:
        if mode == "graphblas":
            return "declined", None
        raise
    except Exception as exc:
        if message:
            return "raised", type(exc).__name__, str(exc)
        return "raised", type(exc).__name__


def weighted(edges, weights, directed=False):
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(1 + max(max(edge) for edge in edges)))
    for (u, v), w in zip(edges, weights, strict=True):
        G.add_edge(u, v, weight=w)
    return G


def random_weighted(seed, directed, values):
    """A sparse random graph with edges weighing `values` at random, on a cycle through all."""
    rng = np.random.default_rng(seed)
    n = 12
    pairs = [(u, v) for u in range(n) for v in range(n) if u != v and (directed or u < v)]
    edges = [pair for pair in pairs if rng.random() < 0.22]
    cycle = [(i, (i + 1) % n) for i in range(n)]  # connected, as the Dijkstra names need
    edges = list(dict.fromkeys(cycle + edges))
    weights = [values[int(k)] for k in rng.integers(0, len(values), len(edges))]
    return weighted(edges, weights, directed)


PATH = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]


def graphs(special):
    """Graphs where some edges weigh `special`, each by a label."""
    out = {}
    for directed in [False, True]:
        d = "directed" if directed else "undirected"
        # The middle edge of a path, with a long way round: a node beyond it is reached the
        # other way, or not at all when directed.
        out[f"{d} path"] = weighted(PATH, [1.0, special, 2.0, 1.5, 10.0], directed)
        out[f"{d} every edge"] = weighted(PATH, [special] * len(PATH), directed)
        for seed in range(3):
            out[f"{d} random {seed}"] = random_weighted(seed, directed, [special, 1.0, 2.5, 0.5])
    return out


NAN_GRAPHS = graphs(NAN)
INF_GRAPHS = graphs(INF)
MINUS_INF_GRAPHS = graphs(-INF)
NEGATIVE_GRAPHS = graphs(-1.0)
FINITE_GRAPHS = graphs(3.0)


def applies(name, G):
    return not (name in UNDIRECTED_ONLY and G.is_directed())


def path_length(G, path):
    """The length of `path` in `G`, or None where it is not a path of finite weights."""
    total = 0
    for u, v in pairwise(path):
        if v not in G[u] or not math.isfinite(w := G[u][v].get("weight", 1)):
            return None
        total += w
    return total


def assert_as_networkx(name, G, got, expected):
    """The same outcome, with float lengths within rounding and a path valid and as short."""
    if name == "bellman_ford_path" and expected[0] == "value":
        path = got[1]
        assert got[0] == "value"
        assert (path[0], path[-1]) == (expected[1][0], expected[1][-1])
        length = path_length(G, path)
        assert length is not None
        assert length == pytest.approx(path_length(G, expected[1]), rel=1e-12)
    else:
        assert got == expected or _close(got, expected)


@pytest.mark.parametrize("label", sorted(NAN_GRAPHS))
@pytest.mark.parametrize("name", BELLMAN_FORD)
def test_bellman_ford_drops_the_edges_networkx_never_relaxes(name, label, backend_priority):
    for G in [NAN_GRAPHS[label], INF_GRAPHS[label]]:
        expected = outcome(name, G, "networkx")
        assert_as_networkx(name, G, outcome(name, G, "graphblas"), expected)  # served
        assert_as_networkx(name, G, outcome(name, G, "automatic", backend_priority), expected)


@pytest.mark.parametrize("directed", [False, True])
def test_a_node_beyond_a_nan_edge_has_no_length(directed):
    G = weighted(PATH, [1.0, NAN, 2.0, 1.5, 10.0], directed)
    got = nx.single_source_bellman_ford_path_length(G, 0, weight="weight", backend="graphblas")
    expected = (
        {0: 0, 1: 1.0, 4: 10.0, 3: 11.5, 2: 13.5} if not directed else {0: 0, 1: 1.0, 4: 10.0}
    )
    assert dict(got) == expected
    assert dict(got) == nx.single_source_bellman_ford_path_length(G, 0, weight="weight")


def test_a_graph_of_nan_edges_reaches_only_the_source():
    G = weighted(PATH, [NAN] * len(PATH))
    got = nx.single_source_bellman_ford_path_length(G, 0, weight="weight", backend="graphblas")
    assert dict(got) == {0: 0}
    assert type(got[0]) is int  # as NetworkX's 0


@pytest.mark.parametrize("label", sorted(MINUS_INF_GRAPHS))
@pytest.mark.parametrize("name", [*BELLMAN_FORD, *DIJKSTRA])
def test_minus_inf_is_left_to_networkx(name, label, backend_priority):
    if name not in _registered_algorithms or not applies(name, MINUS_INF_GRAPHS[label]):
        pytest.skip("not in this NetworkX, or not for this graph")
    G = MINUS_INF_GRAPHS[label]
    assert outcome(name, G, "graphblas") == ("declined", None)
    assert outcome(name, G, "automatic", backend_priority) == outcome(name, G, "networkx")


def looped(special, directed, at, negative):
    """PATH (with -1.0 for its third edge if `negative`) and a self-loop of `special` at `at`.

    Node 5 is reached from no other node.
    """
    weights = [1.0, 2.0, -1.0 if negative else 2.0, 1.5, 10.0]
    G = weighted(PATH, weights, directed)
    G.add_edge(at, at, weight=special)
    return G


LOOPED = {
    f"{'directed' if directed else 'undirected'} {special} at {at}{' negative' * negative}": (
        looped(special, directed, at, negative)
    )
    for directed in [False, True]
    for special in [-INF, INF, NAN, -1.0, 2.0, -1e308, 1e308]
    for at in [0, 2, 5]
    for negative in [False, True]
}


def may_weigh_minus_inf(G):
    """A -inf weight, or a self-loop of an undirected graph that its conversion makes NaN or -inf.

    The conversion adds an undirected loop's weight in twice and takes it out once: inf and -inf
    give NaN, -1e308 gives -inf and 1e308 gives inf.
    """
    for u, v, w in G.edges(data="weight"):
        if u == v and not G.is_directed():
            held = w + w - w
            if math.isnan(held) or held == -INF:
                return True
        elif w == -INF:
            return True
    return False


def may_overflow(G):
    """Whether `n * n` times `G`'s heaviest finite weight, doubled, reaches the largest float."""
    weights = [abs(w) for *_, w in G.edges(data="weight") if math.isfinite(w)]
    return max(weights, default=0.0) * len(G) ** 2 * 2 >= np.finfo(float).max


@pytest.mark.parametrize("label", sorted(LOOPED))
@pytest.mark.parametrize("name", BELLMAN_FORD)
def test_self_loops_as_networkx(name, label, backend_priority):
    """A loop that may weigh -inf, or of +-1e308 on a directed graph, is left to NetworkX.

    Any other is served, as NetworkX. Sums of +-1e308 may overflow; an undirected graph's
    conversion makes a loop of 1e308 inf, which is dropped.
    """
    G = LOOPED[label]
    expected = outcome(name, G, "networkx", message=True)
    got = outcome(name, G, "graphblas", message=True)
    if may_weigh_minus_inf(G) or (may_overflow(G) and G.is_directed()):
        assert got == ("declined", None)
    else:
        assert_as_networkx(name, G, got, expected)
    assert_as_networkx(
        name, G, outcome(name, G, "automatic", backend_priority, message=True), expected
    )


@pytest.mark.parametrize("at", [0, 2])
def test_an_undirected_minus_inf_loop_is_left_to_networkx(at, backend_priority):
    """From the loop NetworkX gives -inf lengths; from another node it finds the -1.0 edge's cycle.

    Which it gives follows the order it walks. The conversion holds NaN for the loop, which
    alone does not tell it from a NaN or inf loop.
    """
    from graphblas_algorithms import Graph, nxapi

    G = looped(-INF, False, at, True)
    assert Graph.from_networkx(G, weight="weight")._A.diag().to_dict() == {
        at: pytest.approx(NAN, nan_ok=True)
    }
    expected = dict.fromkeys(range(5), -INF)
    other = at + 1
    assert nx.single_source_bellman_ford_path_length(G, at) == expected
    with pytest.raises(nx.NetworkXUnbounded):
        nx.single_source_bellman_ford_path_length(G, other)
    with backend_priority("algos"):
        assert nx.single_source_bellman_ford_path_length(G, at) == expected
        assert nx.bellman_ford_path_length(G, at, other) == -INF
        with pytest.raises(nx.NetworkXUnbounded):
            nx.single_source_bellman_ford_path_length(G, other)
    with pytest.raises(NotImplementedError, match="-inf"):
        nxapi.single_source_bellman_ford_path_length(G, at)
    H = looped(-INF, False, at, False)
    with backend_priority("algos"):
        assert nx.negative_edge_cycle(H) == nx.negative_edge_cycle(H, backend="networkx")


@pytest.mark.parametrize("special", [NAN, INF])
def test_a_directed_nan_or_inf_loop_is_still_served(special):
    G = looped(special, True, 2, False)
    got = nx.single_source_bellman_ford_path_length(G, 0, backend="graphblas")
    assert dict(got) == nx.single_source_bellman_ford_path_length(G, 0)


def overflowing():
    """Graphs of finite weights whose sums pass the largest float, each by a label."""
    out = {}
    # -1e308 + -1e308 is -inf, and lengths stop falling before the cycle is found; with
    # isolated nodes the rounds left over make the parents of 1 and 2 point at each other.
    G = weighted([(0, 1), (1, 2), (2, 3), (3, 4)], [1.0, -1e308, -1.0, 1.0])
    G.add_nodes_from([5, 6])
    out["undirected -1e308 edge and isolated nodes"] = G
    out["undirected -1e308 on the path"] = weighted(PATH, [1.0, -1e308, 2.0, 1.5, 10.0])
    out["directed -1e308 twice"] = weighted(PATH, [-1e308, -1e308, 2.0, 1.5, 10.0], True)
    # A NaN as well: the heaviest weight is read past it
    out["directed -1e308 twice, NaN"] = weighted(PATH, [-1e308, -1e308, NAN, 1.5, 10.0], True)
    # NetworkX does not relax an edge to a length of inf: node 2 is not reached
    out["directed 1e308 twice"] = weighted(PATH, [1e308, 1e308, 2.0, 1.5, 10.0], True)
    G = weighted([(0, 1), (1, 2), (2, 3), (3, 4), (2, 1)], [1.0, -1e307, -1.0, 1.0, -1e307], True)
    G.add_nodes_from(range(40))
    out["directed -1e307 cycle on 40 nodes"] = G
    return out


OVERFLOWING = overflowing()


SUMMED = [*BELLMAN_FORD, "average_shortest_path_length bellman-ford", *FLOYD_WARSHALL]


@pytest.mark.parametrize("label", sorted(OVERFLOWING))
@pytest.mark.parametrize("name", SUMMED)
def test_weights_whose_sums_may_overflow_are_left_to_networkx(name, label, backend_priority):
    G = OVERFLOWING[label]
    assert outcome(name, G, "graphblas") == ("declined", None)
    expected = outcome(name, G, "networkx", message=True)
    assert outcome(name, G, "automatic", backend_priority, message=True) == expected


@pytest.mark.parametrize("name", ["single_source_bellman_ford_path_length", "floyd_warshall_numpy"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_overflow_bound(name, sign):
    """Declined where 5 * 5 times the heaviest weight, doubled, reaches the largest float.

    The other weights are near it, so that none is lost from a sum.
    """
    limit = np.finfo(float).max / (2 * 5 * 5)
    for w, declined in [(limit * 0.999, False), (limit * 1.001, True)]:
        G = weighted(PATH, [w / 2, w / 3, sign * w, w / 4, w / 5], directed=True)
        got = outcome(name, G, "graphblas")
        if declined:
            assert got == ("declined", None)
        else:
            assert_as_networkx(name, G, got, outcome(name, G, "networkx"))


def losing():
    """Graphs with a negative weight that a length may lose, each by a label."""
    cycle = [(0, 1), (1, 2), (2, 1)]
    return {
        # 1e300 - 1 is 1e300: NetworkX's loop never shortens the length of 1
        "directed loop lost to 1e300": weighted([(0, 1), (1, 1)], [1e300, -1.0], True),
        # 3 * 2**52 - 1 rounds to 3 * 2**52: lost to a sum of three weights, where no weight is
        # 2**53 times another
        "directed loop lost to three of 2**52": weighted(
            [(0, 1), (1, 2), (2, 3), (3, 3)], [2.0**52] * 3 + [-1.0], True
        ),
        "directed cycle lost to 1e300": weighted(cycle, [1e300, -1.0, 0.5], True),
        "undirected -1 beside 1e300": weighted(PATH, [1e300, -1.0, 2.0, 1.5, 10.0]),
        "directed -1 beside 1e300, no cycle": weighted(PATH, [1e300, -1.0, 2.0, 1.5, 10.0], True),
    }


LOSING = losing()


@pytest.mark.parametrize("label", sorted(LOSING))
@pytest.mark.parametrize("name", SUMMED)
def test_weights_so_far_apart_that_a_sum_may_lose_one_are_left_to_networkx(
    name, label, backend_priority
):
    G = LOSING[label]
    assert outcome(name, G, "graphblas") == ("declined", None)
    expected = outcome(name, G, "networkx", message=True)
    assert outcome(name, G, "automatic", backend_priority, message=True) == expected


def test_a_loop_whose_weight_is_lost_gives_networkx_lengths(backend_priority):
    """From 0 the loop is lost; `negative_edge_cycle` walks from a node of its own, and finds it."""
    G = LOSING["directed loop lost to 1e300"]
    assert nx.single_source_bellman_ford_path_length(G, 0) == {0: 0, 1: 1e300}
    assert nx.negative_edge_cycle(G)
    with backend_priority("algos"):
        assert nx.single_source_bellman_ford_path_length(G, 0) == {0: 0, 1: 1e300}
        assert nx.negative_edge_cycle(G)


@pytest.mark.parametrize("name", ["single_source_bellman_ford_path_length", "floyd_warshall"])
def test_the_lost_weight_bound(name):
    """Declined where 5 * 5 times the heaviest weight, doubled, reaches 2**53 times the lightest.

    The lightest nonzero weight is 0.5; a zero weight and a NaN one are passed over.
    """
    limit = 0.5 * 2**53 / (2 * 5 * 5)
    for w, declined in [(limit * 0.999, False), (limit * 1.001, True)]:
        G = weighted(PATH, [w, 0.0, -0.5, 1.5, 10.0], directed=True)
        G.add_edge(4, 4, weight=NAN)
        if name.startswith("floyd"):
            G.remove_edge(4, 4)
        got = outcome(name, G, "graphblas")
        if declined:
            assert got == ("declined", None)
        else:
            assert_as_networkx(name, G, got, outcome(name, G, "networkx"))


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("name", SUMMED)
def test_weights_far_apart_with_none_negative_are_served(name, directed):
    """A lost positive weight leaves a length within rounding of NetworkX's."""
    G = weighted(PATH, [1e300, 1e-300, 2.0, 1.5, 10.0], directed)
    got = outcome(name, G, "graphblas")
    assert got[0] != "declined"
    assert_as_networkx(name, G, got, outcome(name, G, "networkx"))


@pytest.mark.parametrize("name", SUMMED)
def test_integer_weights_far_apart_are_served(name):
    """Integer sums lose nothing; their own bound is far off here."""
    G = weighted(PATH, [10**15, -1, 2, 1, 10], directed=True)
    got = outcome(name, G, "graphblas")
    assert got[0] != "declined"
    assert_as_networkx(name, G, got, outcome(name, G, "networkx"))


def test_the_lightest_weight_is_read_once_and_only_beside_a_negative_one():
    from graphblas_algorithms import DiGraph
    from graphblas_algorithms.nxapi import floyd_warshall, single_source_bellman_ford_path_length

    G = DiGraph.from_networkx(FINITE_GRAPHS["directed path"], weight="weight")
    single_source_bellman_ford_path_length(G, 0)
    floyd_warshall(G)
    assert "lightest_finite" not in G._cache
    H = weighted(PATH, [0.0, -0.25, 2.0, 1.5, 10.0], directed=True)
    H.add_edge(4, 4, weight=NAN)
    G = DiGraph.from_networkx(H, weight="weight")
    single_source_bellman_ford_path_length(G, 0)
    assert G._cache["lightest_finite"] == 0.25
    G._cache["lightest_finite"] = 1e-300
    with pytest.raises(NotImplementedError, match="lose"):
        single_source_bellman_ford_path_length(G, 0)


def test_a_walk_of_parents_that_comes_back_on_itself_raises():
    """It would otherwise never end, and its list would grow until memory ran out."""
    from graphblas import Vector

    from graphblas_algorithms import Graph
    from graphblas_algorithms.algorithms.shortest_paths.weighted import (
        _reconstruct_path_from_parents as walk,
    )

    G = Graph.from_networkx(FINITE_GRAPHS["undirected path"], weight="weight")
    parents = Vector.from_coo([0, 1, 2, 3, 4], [0, 0, 1, 2, 3])
    assert walk(G, parents, 0, 4, 4) == [0, 1, 2, 3, 4]
    parents[1] = 2
    with pytest.raises(RuntimeError, match="come back"):
        walk(G, parents, 0, 4, 4)


@pytest.mark.parametrize("label", sorted(NEGATIVE_GRAPHS))
@pytest.mark.parametrize("name", DIJKSTRA)
def test_a_negative_weight_is_left_to_networkx_dijkstra(name, label, backend_priority):
    """NetworkX's answer, or its exception with its message, whichever its walk meets."""
    if name not in _registered_algorithms or not applies(name, NEGATIVE_GRAPHS[label]):
        pytest.skip("not in this NetworkX, or not for this graph")
    G = NEGATIVE_GRAPHS[label]
    assert outcome(name, G, "graphblas") == ("declined", None)
    expected = outcome(name, G, "networkx", message=True)
    assert outcome(name, G, "automatic", backend_priority, message=True) == expected


@pytest.mark.parametrize("label", sorted(NEGATIVE_GRAPHS))
@pytest.mark.parametrize("name", [*BELLMAN_FORD, "average_shortest_path_length bellman-ford"])
def test_a_negative_weight_is_served_by_bellman_ford(name, label, backend_priority):
    G = NEGATIVE_GRAPHS[label]
    expected = outcome(name, G, "networkx", message=True)
    assert_as_networkx(name, G, outcome(name, G, "graphblas", message=True), expected)
    assert_as_networkx(
        name, G, outcome(name, G, "automatic", backend_priority, message=True), expected
    )


def test_the_negative_weight_check_reads_the_conversion_once():
    from graphblas_algorithms import Graph
    from graphblas_algorithms.nxapi import eccentricity

    G = Graph.from_networkx(FINITE_GRAPHS["undirected random 0"], weight="weight")
    eccentricity(G, weight="weight")
    assert G._cache["has_negative_edges+"] is False
    assert G._cache["read_apart"] == (False, False, False)


@pytest.mark.parametrize("first", ["eccentricity", "single_source_bellman_ford_path_length"])
def test_negative_edge_cycle_after_another_name_on_the_same_graph(first, backend_priority):
    """The sign of the weights another name read once made a self-loop of 2.0 count as negative.

    The calls share NetworkX's cached conversion, which keeps what each name learned of it.
    """
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 0, 2.0), (0, 1, 2.0), (1, 2, -1.0), (2, 3, 1.0), (3, 0, 5.0)])
    assert nx.negative_edge_cycle(G, backend="networkx") is False
    with backend_priority("algos"):
        if first == "eccentricity":
            nx.eccentricity(G, weight="weight")  # left to NetworkX for the negative weight
        else:
            nx.single_source_bellman_ford_path_length(G, 0)
        assert nx.negative_edge_cycle(G) is False


@pytest.mark.parametrize("label", sorted(NAN_GRAPHS))
@pytest.mark.parametrize("name", [*DIJKSTRA, *FLOYD_WARSHALL])
def test_nan_is_left_to_networkx_where_it_walks_its_own_way(name, label, backend_priority):
    if name not in _registered_algorithms or not applies(name, NAN_GRAPHS[label]):
        pytest.skip("not in this NetworkX, or not for this graph")
    G = NAN_GRAPHS[label]
    assert outcome(name, G, "graphblas") == ("declined", None)
    assert outcome(name, G, "automatic", backend_priority) == outcome(name, G, "networkx")


@pytest.mark.parametrize("label", sorted(INF_GRAPHS))
@pytest.mark.parametrize("name", DIJKSTRA)
def test_plus_inf_is_served_where_dijkstra_adds_it(name, label, backend_priority):
    if name not in _registered_algorithms or not applies(name, INF_GRAPHS[label]):
        pytest.skip("not in this NetworkX, or not for this graph")
    G = INF_GRAPHS[label]
    expected = outcome(name, G, "networkx")
    got = outcome(name, G, "graphblas")
    assert got[0] != "declined"
    assert got == expected or _close(got, expected)
    assert outcome(name, G, "automatic", backend_priority) == got


@pytest.mark.parametrize("special", [INF, -INF])
@pytest.mark.parametrize("name", [*FLOYD_WARSHALL, "average_shortest_path_length bellman-ford"])
def test_infinite_weights_are_left_to_networkx_here(name, special, backend_priority):
    for G in graphs(special).values():
        assert outcome(name, G, "graphblas") == ("declined", None)
        assert outcome(name, G, "automatic", backend_priority) == outcome(name, G, "networkx")


@pytest.mark.parametrize("label", sorted(NAN_GRAPHS))
def test_average_by_bellman_ford_leaves_nan_to_networkx(label, backend_priority):
    name = "average_shortest_path_length bellman-ford"
    G = NAN_GRAPHS[label]
    assert outcome(name, G, "graphblas") == ("declined", None)
    assert outcome(name, G, "automatic", backend_priority) == outcome(name, G, "networkx")


@pytest.mark.parametrize("name", [*BELLMAN_FORD, *DIJKSTRA, *FLOYD_WARSHALL])
def test_finite_weights_are_still_served(name):
    if name not in _registered_algorithms:
        pytest.skip("not in this NetworkX")
    for G in FINITE_GRAPHS.values():
        if applies(name, G):
            assert outcome(name, G, "graphblas")[0] != "declined"


def test_a_nan_in_another_attribute_does_not_stop_ego_graph(backend_priority):
    # The edges' "weight" holds NaN, but the radius is walked by "cost", which none carries.
    G = NAN_GRAPHS["undirected path"]
    expected = nx.ego_graph(G, 0, radius=2, distance="cost")
    got = nx.ego_graph(G.copy(), 0, radius=2, distance="cost", backend="graphblas")
    assert plain(got) == plain(expected)


def test_the_graph_without_the_dropped_edges_is_made_once():
    from graphblas_algorithms import Graph
    from graphblas_algorithms.nxapi import single_source_bellman_ford_path_length

    G = Graph.from_networkx(NAN_GRAPHS["undirected random 0"], weight="weight")
    single_source_bellman_ford_path_length(G, 0)
    H = G._cache["relaxable"]
    single_source_bellman_ford_path_length(G, 1)
    assert G._cache["relaxable"] is H
    assert H._A.nvals < G._A.nvals
    assert not np.isnan(H._A.to_coo()[2]).any()


def _close(got, expected):
    """Equal but for float sums added in another order, as with finite weights."""
    if got[0] != expected[0]:
        return False

    def walk(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(walk(a[k], b[k]) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(walk(x, y) for x, y in zip(a, b, strict=True))
        if isinstance(a, float) and isinstance(b, float) and math.isfinite(a):
            return a == pytest.approx(b, rel=1e-12)
        return a == b

    return walk(got[1], expected[1])
