"""Shortest paths by weight: each path is real and as long as NetworkX says the shortest is."""

from contextlib import nullcontext
from itertools import accumulate, pairwise, repeat

import graphblas as gb
import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms.shortest_paths import weighted
from graphblas_algorithms.interface import Dispatcher

INF = float("inf")
WEIGHTS = {
    "integers": [1, 2, 3],
    "sums that round": [0.1, 0.2, 0.3, 0.7],
    "zeros": [0, 0, 1],
    "one weight": [0.1],
    "too large for a float": [2**53, 2**53 + 1, 1],
    "inf": [1.0, 2.0, INF],
}


def random_graphs(seed, weights, *, acyclic=False):
    """The same graph twice. Neither the labels nor the ids of ours follow the node order."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 12))
    directed = seed % 2 or acyclic
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(rng.permutation(n).tolist())
    for u, v in rng.integers(0, n, (int(rng.integers(0, 3 * n)), 2)).tolist():
        if not acyclic or u < v:
            G.add_edge(u, v, weight=weights[rng.integers(len(weights))])
    H = (ga.DiGraph if directed else ga.Graph).from_networkx(G, weight="weight")
    ids = rng.permutation(n)
    key_to_id = {key: int(np.flatnonzero(ids == i)[0]) for i, key in enumerate(G)}
    return G, type(H)(H._A[ids, ids].new(), key_to_id=key_to_id, weight="weight")


def length(G, path, *, start=None, end=None):
    assert start is None or path[0] == start
    assert end is None or path[-1] == end
    assert len(set(path)) == len(path)
    return sum(G.edges[edge]["weight"] for edge in pairwise(path))


def check(G, paths, lengths, *, toward=None):
    """`paths` goes to each node, or from each to `toward`, with the least `lengths`."""
    assert {
        node: length(G, path, start=node, end=toward) if toward is not None else length(G, path)
        for node, path in paths.items()
    } == pytest.approx(lengths)
    if toward is None:
        assert all(path[-1] == node for node, path in paths.items())


@pytest.fixture(params=["in parts", "at once"])
def parts(request, monkeypatch):
    """Whether Dijkstra takes a few nodes and a few sources at a time."""
    if request.param == "in parts":
        monkeypatch.setattr(weighted, "_LEAST_NODES", 3)
        monkeypatch.setattr(weighted, "_MOST_LENGTHS", 10)


@pytest.mark.usefixtures("parts")
@pytest.mark.parametrize("weights", sorted(WEIGHTS))
def test_paths(weights):
    for seed in range(8):
        G, H = random_graphs(seed, WEIGHTS[weights])
        nodes = list(G)
        source, target = nodes[0], nodes[-1]
        for method, family in (("dijkstra", "dijkstra"), ("bellman-ford", "bellman_ford")):
            options = {"weight": "weight", "method": method}
            want = dict(getattr(nx, f"all_pairs_{family}_path_length")(G))
            for all_paths in (
                dict(getattr(nx, f"all_pairs_{family}_path")(H)),
                dict(nx.shortest_path(H, **options)),
            ):
                assert all_paths.keys() == want.keys()
                for node, paths in all_paths.items():
                    check(G, paths, want[node])
            lengths, paths = getattr(nx, f"single_source_{family}")(H, source)
            assert lengths == pytest.approx(want[source])
            check(G, paths, want[source])
            check(G, getattr(nx, f"single_source_{family}_path")(H, source), want[source])
            check(G, nx.shortest_path(H, source, **options), want[source])
            to_target = {node: want[node][target] for node in G if target in want[node]}
            check(G, nx.shortest_path(H, target=target, **options), to_target, toward=target)

            all_lengths = dict(nx.shortest_path_length(H, **options))
            assert all_lengths == {u: pytest.approx(d) for u, d in want.items()}
            for kwargs, some in (
                ({"source": source}, want[source]),
                ({"target": target}, to_target),
            ):
                got = nx.shortest_path_length(H, **kwargs, **options)
                assert got == pytest.approx(some)

            calls = [(f"single_source_{family}", {}), (f"{family}_path", {})]
            calls += [("shortest_path", options), ("shortest_path_length", options)]
            if family == "dijkstra":
                calls.append(("bidirectional_dijkstra", {}))
            for name, kwargs in calls:
                func = getattr(nx, name)
                if target not in want[source]:
                    with pytest.raises(nx.NetworkXNoPath) as theirs:
                        func(G, source, target, **kwargs)
                    with pytest.raises(nx.NetworkXNoPath) as ours:
                        func(H, source, target, **kwargs)
                    assert str(ours.value) == str(theirs.value)
                    continue
                found = func(H, source, target, **kwargs)
                shortest = pytest.approx(want[source][target])
                if name == "shortest_path_length":
                    assert found == shortest
                    continue
                if isinstance(found, tuple):
                    assert found[0] == shortest
                    found = found[1]
                assert length(G, found, start=source, end=target) == shortest
        lengths, paths = nx.multi_source_dijkstra(H, nodes[::2])
        want = nx.multi_source_dijkstra_path_length(G, nodes[::2])
        assert lengths == pytest.approx(want)
        check(G, paths, want)
        assert all(path[0] in nodes[::2] for path in paths.values())
        assert set(nx.johnson(H)) == set(nodes)


@pytest.mark.usefixtures("parts")
@pytest.mark.parametrize("cutoff", [-1, 0, 0.3, 2, INF, float("nan")])
def test_cutoff(cutoff):
    for seed in range(4):
        for weights in ("sums that round", "zeros", "one weight", "inf"):
            G, H = random_graphs(seed, WEIGHTS[weights])
            want = dict(nx.all_pairs_dijkstra_path_length(G, cutoff))
            for node, (lengths, paths) in nx.all_pairs_dijkstra(H, cutoff):
                assert lengths == pytest.approx(want[node])
                check(G, paths, want[node])
                check(G, nx.single_source_dijkstra_path(H, node, cutoff), want[node])
                check(G, nx.multi_source_dijkstra_path(H, [node], cutoff), want[node])
            assert dict(nx.all_pairs_dijkstra_path(H, cutoff)).keys() == want.keys()
            source, target = next(iter(G)), [*G][-1]
            if target in want[source]:
                found = nx.single_source_dijkstra(H, source, target, cutoff)
                assert found[0] == pytest.approx(want[source][target])
            else:
                with pytest.raises(nx.NetworkXNoPath, match=f"No path to {target}"):
                    nx.single_source_dijkstra(H, source, target, cutoff)


def within(G, cutoff):
    """What each function with a cutoff finds from node 0: a dict of lengths, or else the nodes."""
    R, by_label = G.reverse(), G.vector_to_dict
    options = {"weighted": True, "cutoff": cutoff}
    yield by_label(ga.distance_from(G, [0], **options))
    yield by_label(ga.distance_to(R, [0], **options))
    yield by_label(ga.distances(G, [0], **options)[0, :].new())
    yield by_label(ga.distances(R, None, [0], **options)[:, 0].new())
    yield by_label(ga.lengths_and_paths(G, [0], **options)[0])
    yield by_label(dict(ga.all_pairs_lengths_and_paths(G, **options))[0][0])
    yield ga.predecessor_and_length(G, 0, **options)[1]
    yield set(ga.ego_graph(G, 0, cutoff, weighted=True))
    yield set(ga.ego_graph(R, 0, cutoff, weighted=True, direction="in"))
    yield set(nx.ego_graph(G, 0, cutoff, distance="weight"))
    yield dict(nx.all_pairs_dijkstra(G, cutoff))[0][0]
    yield dict(nx.all_pairs_dijkstra_path_length(G, cutoff))[0]
    yield set(dict(nx.all_pairs_dijkstra_path(G, cutoff))[0])
    yield nx.dijkstra_predecessor_and_distance(G, 0, cutoff)[1]
    for name in ("single_source_dijkstra", "multi_source_dijkstra"):
        start = 0 if name.startswith("single") else [0]
        yield getattr(nx, name)(G, start, cutoff=cutoff)[0]
        yield getattr(nx, f"{name}_path_length")(G, start, cutoff)
        yield set(getattr(nx, f"{name}_path")(G, start, cutoff))


@pytest.mark.parametrize("weight", [0.1, 0.3, np.float32(0.1)])
def test_a_cutoff_that_is_a_length(weight):
    """All weights are the same, and 0.1 added k times is often not k * 0.1."""
    n = 12
    ids = np.random.default_rng(1).permutation(n)
    A = gb.Matrix.from_coo(ids[:-1], ids[1:], np.full(n - 1, weight), nrows=n, ncols=n)
    G = ga.DiGraph(A, key_to_id=dict(enumerate(ids.tolist())), weight="weight")
    sums = list(accumulate(repeat(float(weight), n - 1), initial=0))
    for k in range(1, n):
        for cutoff in (np.nextafter(sums[k], 0), sums[k], np.nextafter(sums[k], 9)):
            want = {node: length for node, length in enumerate(sums) if length <= cutoff}
            for i, got in enumerate(within(G, cutoff)):
                assert got == (set(want) if isinstance(got, set) else want), i
                assert isinstance(got, set) or {*map(type, got.values())} == {float}, i
            found = []
            for func in (nx.single_source_dijkstra, nx.multi_source_dijkstra, nx.astar_path_length):
                start = [0] if func is nx.multi_source_dijkstra else 0
                with nullcontext() if k in want else pytest.raises(nx.NetworkXNoPath):
                    found.append(func(G, start, k, cutoff=cutoff))
            path = sums[k], list(range(k + 1))
            assert found == ([path, path, sums[k]] if k in want else [])


def test_negative_weights():
    """Also with a cutoff that a path passes and comes back under, and with several sources."""
    for seed in range(40):
        G, H = random_graphs(seed, [4, 2, 1, -1, -3], acyclic=True)
        want = dict(nx.all_pairs_bellman_ford_path_length(G))
        for name in ("johnson", "all_pairs_bellman_ford_path", "all_pairs_dijkstra_path"):
            for node, paths in dict(getattr(nx, name)(H)).items():
                check(G, paths, want[node])
        for node, (lengths, paths) in nx.all_pairs_dijkstra(H, cutoff=1):
            near = {v: x for v, x in want[node].items() if x <= 1 or v == node}
            assert lengths == near
            check(G, paths, near)
        nearest = {v: min(d[v] for d in want.values() if v in d) for v in G}
        lengths, paths = nx.multi_source_dijkstra(H, list(G))
        assert lengths == nearest
        check(G, paths, nearest)


@pytest.mark.usefixtures("parts")
@pytest.mark.parametrize("weights", [[0, 1, 2, 5], [0.0, 0.3, 1.7, 2.5], [0, 2**54, 2**55]])
@pytest.mark.parametrize("cutoff", [None, 1, -1])
def test_all_pairs_with_negative_weights(weights, cutoff):
    """The same as from each node, with one search for the heights of all, unless they are large."""
    rng = np.random.default_rng(4)
    for _ in range(6):
        n = int(rng.integers(2, 24))
        tails, heads = rng.integers(0, n, (2, 2 * n))
        height = rng.choice(weights, n)
        # Round a cycle the heights cancel, so none is negative
        values = rng.choice(weights, 2 * n) + height[tails] - height[heads]
        A = gb.Matrix.from_coo(tails, heads, values, nrows=n, ncols=n, dup_op="min")
        ids = rng.permutation(n).tolist()
        G = ga.DiGraph(A, key_to_id=dict(zip("abcdefghijklmnopqrstuvwxyz", ids, strict=False)))
        edges = {(G.id_to_key[i], G.id_to_key[j]): w for i, j, w in zip(*_lists(A), strict=True)}
        got = dict(ga.algorithms.all_pairs_lengths_and_paths(G, cutoff=cutoff))
        assert got.keys() == set(G)
        for node, (lengths, paths) in got.items():
            want, _ = ga.algorithms.lengths_and_paths(G, [node], cutoff=cutoff)
            assert lengths.dtype == want.dtype
            assert G.vector_to_dict(lengths) == pytest.approx(G.vector_to_dict(want))
            for end, path in paths.items():
                assert (path[0], path[-1]) == (node, end)
                length = sum(edges[edge] for edge in pairwise(path))
                assert length == pytest.approx(lengths[G._key_to_id[end]].new().value)
            assert paths.keys() == set(G.vector_to_dict(lengths))


def _lists(A):
    return [x.tolist() for x in A.to_coo()]


def test_all_pairs_with_negative_weights_search_once(monkeypatch):
    G = ga.DiGraph(gb.Matrix.from_coo([0, 1, 2], [1, 2, 0], [-1, 2, 3]), weight="weight")
    monkeypatch.setattr(weighted, "_search", None)
    assert dict(nx.johnson(G))[0] == {0: [0], 1: [0, 1], 2: [0, 1, 2]}
    assert dict(nx.all_pairs_bellman_ford_path(G))[2] == {2: [2], 0: [2, 0], 1: [2, 0, 1]}
    G = ga.DiGraph(gb.Matrix.from_coo([0, 1, 2], [1, 2, 0], [-1, -2, 2]), weight="weight")
    with pytest.raises(nx.NetworkXUnbounded, match="Negative cycle"):
        nx.johnson(G)


@pytest.mark.parametrize("large", [-1e3, -1e6, -1e12, -1e14, -1e300])
def test_all_pairs_with_weights_large_and_small(large):
    """The small ones count on the paths from "b", which the large one is not on."""
    G = nx.DiGraph()
    G.add_weighted_edges_from([("a", "b", large), ("b", "c", 1e-3), ("b", "d", 2e-4)])
    G.add_edge("d", "c", weight=3e-4)
    H = ga.DiGraph.from_networkx(G, weight="weight")
    assert nx.johnson(H)["b"]["c"] == ["b", "d", "c"]
    lengths, paths = dict(ga.algorithms.all_pairs_lengths_and_paths(H))["b"]
    assert paths == {"b": ["b"], "c": ["b", "d", "c"], "d": ["b", "d"]}
    want = {"b": 0, "c": 5e-4, "d": 2e-4}
    assert H.vector_to_dict(lengths) == pytest.approx(want, rel=1e-6)


def test_all_pairs_with_a_weight_of_minus_inf():
    A = gb.Matrix.from_coo([0, 1, 3], [1, 2, 4], [-INF, 1, 2], nrows=5, ncols=5)
    paths = dict(nx.all_pairs_bellman_ford_path(ga.DiGraph(A, weight="weight")))
    assert paths[0] == {0: [0], 1: [0, 1], 2: [0, 1, 2]}
    assert paths[3] == {3: [3], 4: [3, 4]}


NEGATIVE_CYCLE = pytest.raises(ga.algorithms.exceptions.Unbounded, match="Negative cycle")


@pytest.mark.parametrize(
    ("edges", "from_1", "from_3"),
    [
        ([(3, 1, 1), (1, 2, -INF), (2, 1, 1), (4, 3, 1)], NEGATIVE_CYCLE, NEGATIVE_CYCLE),
        ([(1, 2, -INF), (2, 1, -INF), (2, 0, INF)], NEGATIVE_CYCLE, nullcontext()),
        ([(1, 3, 1), (4, 2, -INF), (2, 4, 1)], nullcontext(), nullcontext()),
        ([(1, 2, -INF), (2, 3, 1)], nullcontext(), nullcontext()),
        ([(1, 2, -INF), (2, 1, INF)], nullcontext(), nullcontext()),
        ([(1, 2, INF), (2, 4, -INF), (4, 2, 1)], nullcontext(), nullcontext()),
        ([(1, 2, INF), (2, 2, -1)], nullcontext(), nullcontext()),
    ],
)
def test_a_cycle_through_minus_inf(edges, from_1, from_3):
    """It raises where the search reaches one, as for any other negative cycle."""
    tails, heads, values = zip(*edges, strict=True)
    G = ga.DiGraph(gb.Matrix.from_coo(tails, heads, values, dtype=float, nrows=5, ncols=5))
    for source, outcome in ((1, from_1), (3, from_3)):
        for search in (
            lambda source: ga.distance_from(G, [source]),
            lambda source: ga.distance_from(G, [source], cutoff=1),
            lambda source: ga.distances(G, [source]),
            lambda source: ga.algorithms.lengths_and_paths(G, [source]),
        ):
            with outcome:
                search(source)
    with NEGATIVE_CYCLE if ga.algorithms.negative_edge_cycle(G) else nullcontext():
        assert len(dict(ga.algorithms.all_pairs_lengths_and_paths(G))) == 5


def test_a_length_of_inf_past_a_node_that_comes_to_minus_inf():
    """0 -> 2 -> 3 is inf long before the path to 2 by way of 1 is found, and after."""
    A = gb.Matrix.from_coo([0, 0, 1, 2], [2, 1, 2, 3], [-1, -1, -INF, INF], nrows=4, ncols=4)
    _, paths = ga.algorithms.lengths_and_paths(ga.DiGraph(A), [0])
    assert paths == {0: [0], 1: [0, 1], 2: [0, 1, 2], 3: [0, 1, 2, 3]}


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_path_with_an_edge_of_inf_is_inf_long():
    """Also if another is -inf. A sum of NaN once hid the longer way to "c", of finite length."""
    edges = ["ab", "bc", "bf", "ad", "de", "ec"]
    weights = [-INF, INF, INF, 1, 1, 1]
    G = ga.DiGraph.from_edges(*zip(*edges, strict=True), weights, nodes="fcaebd")
    lengths = {"a": 0, "b": -INF, "c": 3, "d": 1, "e": 2, "f": INF}
    paths = {
        "a": ["a"],
        "b": ["a", "b"],
        "c": [*"adec"],
        "d": [*"ad"],
        "e": [*"ade"],
        "f": [*"abf"],
    }

    assert G.vector_to_dict(ga.distance_from(G, ["a"])) == lengths
    assert G.vector_to_dict(ga.nearest_source(G, ["a"]).distance) == lengths
    assert G.vector_to_dict(ga.distances(G, ["a"])[0, :].new()) == lengths
    assert {v: ga.shortest_path_length(G, "a", v) for v in lengths} == lengths
    assert {v: ga.shortest_path(G, "a", v) for v in lengths} == paths
    assert {v: list(ga.all_shortest_paths(G, "a", v)) for v in lengths} == {
        v: [path] for v, path in paths.items()
    }
    before = {v: path[-2:-1] for v, path in paths.items()}
    assert ga.predecessor_and_length(G, "a") == (before, lengths)
    predecessor, distance = ga.floyd_warshall_predecessor_and_distance(G)
    assert G.matrix_to_dicts(distance)["a"] == lengths
    last = G.matrix_to_dicts(predecessor, values_are_keys=True)["a"]
    assert {v: [u] for v, u in last.items()} == {v: u for v, u in before.items() if u}
    for found in [
        ga.lengths_and_paths(G, ["a"]),
        dict(ga.all_pairs_lengths_and_paths(G))["a"],
    ]:
        assert (G.vector_to_dict(found[0]), found[1]) == (lengths, paths)

    H = type(G)(G.matrix, key_to_id=dict(G._key_to_id), weight="weight")
    assert nx.single_source_dijkstra(H, "a") == (lengths, paths)
    assert nx.dijkstra_predecessor_and_distance(H, "a") == (before, lengths)
    assert nx.johnson(H)["a"] == paths


def test_no_path_takes_an_edge_of_nan_unless_edges_are_counted():
    """Beside one of inf, it looked as good as that."""
    nan = float("nan")
    G = ga.DiGraph.from_coo([0, 0, 2, 1], [1, 2, 1, 3], [INF, 1.0, nan, nan])
    predecessor, distance = ga.floyd_warshall_predecessor_and_distance(G)
    assert G.vector_to_dict(predecessor[0, :].new()) == {1: 0, 2: 0}
    assert G.vector_to_dict(distance[0, :].new()) == {0: 0, 1: INF, 2: 1}
    predecessor, distance = ga.floyd_warshall_predecessor_and_distance(G, weighted=False)
    assert G.vector_to_dict(predecessor[0, :].new()) == {1: 0, 2: 0, 3: 1}
    assert G.vector_to_dict(distance[0, :].new()) == {0: 0, 1: 1, 2: 1, 3: 2}


def test_a_cycle_that_rounding_makes_shorter_than_nothing():
    """0.1 + 0.2 - 0.3 is more than 0, and -0.3 + 0.1 + 0.2 is not."""
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [(0, 1, 1.0), (1, 2, 0.1), (2, 3, 0.2), (3, 1, -0.3), (3, 4, 0.0), (4, 3, 0.0)]
    )
    H = ga.DiGraph.from_networkx(G, weight="weight")
    paths = nx.single_source_bellman_ford_path(H, 0)
    assert paths == {0: [0], 1: [0, 1], 2: [0, 1, 2], 3: [0, 1, 2, 3], 4: [0, 1, 2, 3, 4]}


def test_lengths_without_weights():
    for seed in range(20):
        G, H = random_graphs(seed, [1.5, 2.5])
        want = dict(nx.all_pairs_shortest_path_length(G))
        assert dict(nx.shortest_path_length(H)) == want
        for node, lengths in want.items():
            assert nx.shortest_path_length(H, node) == lengths
            for end, steps in lengths.items():
                assert nx.shortest_path_length(H, node, end) == steps
                assert nx.shortest_path_length(H, target=end)[node] == steps


def test_errors():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, -3), (2, 0, 1), (3, 4, 1)])
    H = ga.DiGraph.from_networkx(G, weight="weight")
    by_weight = {"weight": "weight"}
    calls = [
        lambda G: nx.single_source_dijkstra(G, 0),
        lambda G: nx.dijkstra_path(G, 0, 3),
        lambda G: nx.dijkstra_path_length(G, 0, 3),
        lambda G: nx.dijkstra_path(G, 9, 0),
        lambda G: nx.dijkstra_path(G, 3, 9),
        lambda G: nx.multi_source_dijkstra(G, []),
        lambda G: nx.multi_source_dijkstra(G, [3, 9]),
        lambda G: nx.bidirectional_dijkstra(G, 9, 0),
        lambda G: nx.bidirectional_dijkstra(G, 0, 9),
        lambda G: nx.bidirectional_dijkstra(G, 3, 0),
        lambda G: dict(nx.all_pairs_dijkstra(G)),
        lambda G: nx.single_source_bellman_ford(G, 0),
        lambda G: nx.single_source_bellman_ford_path_length(G, 0),
        lambda G: nx.bellman_ford_predecessor_and_distance(G, 0),
        lambda G: nx.single_source_bellman_ford(G, 0, 9),
        lambda G: nx.single_source_bellman_ford(G, 3, 9),
        lambda G: nx.single_source_bellman_ford(G, 9),
        lambda G: nx.single_source_bellman_ford(G, 9, 9),
        lambda G: nx.bellman_ford_path(G, 3, 0),
        lambda G: dict(nx.all_pairs_bellman_ford_path(G)),
        lambda G: dict(nx.all_pairs_bellman_ford_path_length(G)),
        nx.johnson,
        lambda G: nx.shortest_path(G, 9, **by_weight),
        lambda G: nx.shortest_path(G, target=9, **by_weight),
        lambda G: nx.shortest_path(G, 9, method="bellman-ford", **by_weight),
        lambda G: nx.shortest_path(G, 0, method="other", **by_weight),
        lambda G: nx.shortest_path_length(G, 9),
        lambda G: nx.shortest_path_length(G, target=9),
        lambda G: nx.shortest_path_length(G, 9, 0),
        lambda G: nx.shortest_path_length(G, 0, 9),
        lambda G: nx.shortest_path_length(G, 3, 0),
        lambda G: nx.shortest_path_length(G, 0, **by_weight),
        lambda G: nx.shortest_path_length(G, 9, **by_weight),
        lambda G: nx.shortest_path_length(G, target=9, **by_weight),
        lambda G: nx.shortest_path_length(G, 3, 9, **by_weight),
        lambda G: nx.shortest_path_length(G, 3, 9, method="bellman-ford", **by_weight),
        lambda G: nx.shortest_path_length(G, method="other"),
    ]
    for call in calls:
        with pytest.raises(Exception) as theirs:  # noqa: PT011
            call(G)
        with pytest.raises(theirs.type) as ours:
            call(H)
        # Ours may go on to say where the negative cycle is
        assert str(ours.value).startswith(str(theirs.value))


def test_a_path_from_a_node_to_itself():
    H = ga.Graph.from_networkx(nx.path_graph(3), weight="weight")
    assert nx.single_source_dijkstra(H, 1, 1) == nx.bidirectional_dijkstra(H, 1, 1) == (0, [1])
    assert nx.single_source_bellman_ford(H, 1, 1) == (0, [1])
    assert nx.multi_source_dijkstra(H, [0, 1], 1) == (0, [1])


def test_a_source_that_rounding_puts_less_than_0_from_itself():
    """Its path is still the one of no edges, and the paths to the others start there."""
    G = nx.DiGraph()
    G.add_nodes_from(range(8))  # more nodes, more rounds, and the lengths settle
    G.add_weighted_edges_from([(0, 1, -0.1), (1, 2, -0.1), (2, 3, -0.1), (3, 0, 0.3)])
    lengths, paths = nx.single_source_bellman_ford(G, 0, backend="graphblas")
    assert -1e-15 < lengths[0] < 0
    assert paths == {0: [0], 1: [0, 1], 2: [0, 1, 2], 3: [0, 1, 2, 3]}
    assert paths == nx.single_source_bellman_ford_path(G, 0)
    # Nor does it start at another source that is farther away
    G.add_edge(4, 0, weight=1.0)
    G = ga.DiGraph.from_networkx(G, weight="weight")
    assert ga.algorithms.lengths_and_paths(G, [0, 4])[1] == {**paths, 4: [4]}


def test_minimum_cycle_basis_by_these_paths(monkeypatch):
    """NetworkX finds it with `shortest_path`. Of several bases of the least weight, any will do."""
    served = []

    def shortest_path(*args, **kwargs):
        served.append(args)
        return nxapi.shortest_path(*args, **kwargs)

    monkeypatch.setattr(Dispatcher, "should_run", staticmethod(lambda *_args: True))
    monkeypatch.setattr(Dispatcher, "shortest_path", staticmethod(shortest_path))
    for seed in range(20):
        G = nx.gnp_random_graph(8, 0.5, seed=seed)
        for i, (_, _, data) in enumerate(G.edges(data=True)):
            data["weight"] = [1, 2, 5][i % 3]
        number = {frozenset(edge): i for i, edge in enumerate(G.edges)}
        want = nx.minimum_cycle_basis(G, weight="weight")
        # `with nx.config.backend_priority(shortest_path=...)` would leave the entry there
        with monkeypatch.context() as m:
            m.setattr(nx.config.backend_priority, "shortest_path", ["graphblas"], raising=False)
            got = nx.minimum_cycle_basis(G, weight="weight")
        assert sum(cycle_weight(G, c) for c in got) == sum(cycle_weight(G, c) for c in want)
        # Independent: as sets of edges, none is the symmetric difference of others
        basis = []
        for cycle in got:
            assert len(set(cycle)) == len(cycle)
            edges = sum(1 << number[frozenset(edge)] for edge in pairwise([*cycle, cycle[0]]))
            for other in basis:
                edges = min(edges, edges ^ other)
            assert edges
            basis.append(edges)
        assert len(got) == len(want)
    assert served


def cycle_weight(G, cycle):
    return sum(G.edges[edge]["weight"] for edge in pairwise([*cycle, cycle[0]]))
