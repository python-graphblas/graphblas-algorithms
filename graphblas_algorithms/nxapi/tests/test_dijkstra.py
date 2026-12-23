"""The Dijkstra lengths against NetworkX's, and against its Bellman-Ford for a negative weight."""

from itertools import pairwise

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

INF = float("inf")
WEIGHTS = {
    "none": None,
    "integers": [1, 2, 3, 7],
    "floats": [0.1, 0.25, 1.5, 3.0],
    "one": [0.1],
    "zero": [0, 0, 2],
    "inf": [1.0, 2.0, INF],
}


def random_graph(seed, weights, *, acyclic=False):
    """Directed for an odd seed. Self-loops, isolated nodes, and labels out of order."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 20))
    G = nx.empty_graph(0, create_using=nx.DiGraph if seed % 2 or acyclic else nx.Graph)
    G.add_nodes_from(rng.permutation(n).tolist())
    for u, v in rng.integers(0, n, (int(rng.integers(0, 2 * n + 1)), 2)).tolist():
        if acyclic and u >= v:
            continue
        weight = {} if weights is None else {"weight": weights[rng.integers(len(weights))]}
        G.add_edge(u, v, **weight)
    return G, (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(
        G, weight=None if weights is None else "weight"
    )


@pytest.fixture(params=[0, 1, 32])
def rounds(request, monkeypatch):
    """How many rounds a search takes before SciPy's Dijkstra takes over; 0 as in a small graph."""
    module = ga.algorithms.shortest_paths.weighted
    if request.param:
        monkeypatch.setattr(module, "_MOST_ROUNDS", request.param)
        monkeypatch.setattr(module, "_SMALL", 0)
    monkeypatch.setattr(module, "_FIRST_EDGES", -(2**60))  # no search in Python before them
    # So that a search takes some of the nodes, from some of the sources
    monkeypatch.setattr(module, "_MOST_LENGTHS", 30)
    monkeypatch.setattr(module, "_LEAST_NODES", 3)


@pytest.mark.usefixtures("rounds")
@pytest.mark.parametrize("weights", sorted(WEIGHTS))
@pytest.mark.parametrize("cutoff", [None, 0, 0.6, 3, INF, float("nan")])
def test_lengths(weights, cutoff):
    for seed in range(8):
        G, H = random_graph(seed, WEIGHTS[weights])
        want = {u: pytest.approx(d) for u, d in nx.all_pairs_dijkstra_path_length(G, cutoff)}
        for chunksize in (None, 1, 3):
            got = nx.all_pairs_dijkstra_path_length(H, cutoff, chunksize=chunksize)
            assert {u: dict(d) for u, d in got} == want
        nodes = list(G)
        for u in nodes[:3]:
            assert dict(nx.single_source_dijkstra_path_length(H, u, cutoff)) == want[u]
        for sources in ({nodes[0], nodes[-1]}, nodes[::2] * 2):
            got = dict(nx.multi_source_dijkstra_path_length(H, sources, cutoff))
            assert got == pytest.approx(nx.multi_source_dijkstra_path_length(G, sources, cutoff))


@pytest.mark.usefixtures("rounds")
@pytest.mark.parametrize("weights", sorted(WEIGHTS))
def test_the_length_to_one_node(weights):
    for seed in range(8):
        G, H = random_graph(seed, WEIGHTS[weights])
        lengths = dict(nx.all_pairs_dijkstra_path_length(G))
        for u in list(G)[:2]:
            for v in G:
                if v in lengths[u]:
                    assert nx.dijkstra_path_length(H, u, v) == pytest.approx(lengths[u][v])
                    if lengths[u][v] < INF:
                        path = nx.bellman_ford_path(H, u, v)
                        assert (path[0], path[-1]) == (u, v)
                        length = sum(G.edges[edge].get("weight", 1) for edge in pairwise(path))
                        assert length == pytest.approx(lengths[u][v])
                else:
                    with pytest.raises(nx.NetworkXNoPath, match=f"Node {v} not reachable from {u}"):
                        nx.dijkstra_path_length(H, u, v)


def test_no_length_is_within_a_negative_cutoff_but_the_source_s():
    G = nx.path_graph(50)
    assert dict(nx.single_source_dijkstra_path_length(G, 3, -1, backend="graphblas")) == {3: 0}


@pytest.mark.usefixtures("rounds")
def test_integers_too_large_for_a_float_stay_exact():
    G = nx.path_graph(4)
    nx.set_edge_attributes(G, {(0, 1): 2**53, (1, 2): 1, (2, 3): 2**53}, "weight")
    H = ga.Graph.from_networkx(G, weight="weight")
    assert nx.dijkstra_path_length(H, 0, 3) == 2**54 + 1


@pytest.mark.usefixtures("rounds")
def test_a_sum_that_overflows_is_an_infinite_length():
    """The node is reached all the same."""
    G = nx.path_graph(40)
    nx.set_edge_attributes(G, {(u, v): 1e308 if u else 1.0 for u, v in G.edges}, "weight")
    G.add_node("apart")
    H = ga.Graph.from_networkx(G, weight="weight")
    want = dict(nx.all_pairs_dijkstra_path_length(G))
    assert {u: dict(d) for u, d in nx.all_pairs_dijkstra_path_length(H)} == want
    assert dict(nx.single_source_dijkstra_path_length(H, 0)) == want[0]
    assert nx.dijkstra_path_length(H, 0, 39) == INF
    with pytest.raises(nx.NetworkXNoPath):
        nx.dijkstra_path_length(H, 0, "apart")


def test_a_long_path():
    """Past the rounds of Bellman-Ford, with the numbers the default allows."""
    G = nx.path_graph(300)
    nx.set_edge_attributes(G, {(u, v): u % 7 + 1 for u, v in G.edges}, "weight")
    nx.add_path(G, [0, "a", "b"], weight=10**4)
    H = ga.Graph.from_networkx(G, weight="weight")
    got = nx.single_source_dijkstra_path_length(H, 0)
    assert dict(got) == nx.single_source_dijkstra_path_length(G, 0)
    assert all(type(length) is int for length in dict(got).values())
    assert nx.bellman_ford_path(H, 0, 299) == list(range(300))


@pytest.mark.usefixtures("rounds")
@pytest.mark.parametrize("cutoff", [None, -1, 0, 1, 3])
def test_a_negative_weight_without_a_negative_cycle(cutoff):
    """The lengths are the least ones, also where a path goes over `cutoff` and comes back."""
    for seed in range(20):
        G, H = random_graph(seed, [4, 2, 1, -1, -3], acyclic=True)
        lengths = dict(nx.all_pairs_bellman_ford_path_length(G))
        limit = INF if cutoff is None else cutoff
        want = {u: {v: x for v, x in d.items() if x <= limit or u == v} for u, d in lengths.items()}
        got = nx.all_pairs_dijkstra_path_length(H, cutoff)
        assert {u: dict(d) for u, d in got} == want
        for u in G:
            assert dict(nx.single_source_dijkstra_path_length(H, u, cutoff)) == want[u]
        nearest = {}
        for d in lengths.values():
            for v, x in d.items():
                nearest[v] = min(x, nearest.get(v, 0))
        assert dict(nx.multi_source_dijkstra_path_length(H, list(G))) == nearest


@pytest.mark.parametrize("dtype", ["INT64", "FP64", "FP32"])
@pytest.mark.parametrize("cutoff", [None, 0.9])
@pytest.mark.parametrize("least_nodes", [1, 4, 256])
def test_batched_lengths_are_the_same_to_the_last_bit(monkeypatch, dtype, cutoff, least_nodes):
    """Betweenness and the Floyd-Warshall predecessors compare sums of them for equality."""
    module = ga.algorithms.shortest_paths.weighted
    monkeypatch.setattr(module, "_LEAST_NODES", least_nodes)
    for seed in range(20):
        _, H = random_graph(seed, [1, 2, 3] if dtype == "INT64" else [0.1, 0.2, 0.3, 0.7])
        H = type(H)(H._A.dup(dtype), key_to_id=H._key_to_id, weight="weight")
        sources = [*H][::-2] * 2
        for nodes in (None, sources):
            results = []
            for rounds in (1, 1000):
                monkeypatch.setattr(module, "_MOST_ROUNDS", rounds)
                results.append(module.bellman_ford_path_lengths(H, nodes, cutoff=cutoff))
            assert results[0].isequal(results[1], check_dtype=True)


def test_lengths_in_a_dtype_that_cuts_the_weights(monkeypatch):
    """Each weight is cut to an integer, however many edges the path has."""
    G = nx.path_graph(5)
    nx.set_edge_attributes(G, 1.75, "weight")
    G.edges[0, 1]["weight"] = 1.5
    H = ga.Graph.from_networkx(G, weight="weight")
    module = ga.algorithms.shortest_paths.weighted
    for rounds in (1, 32):
        monkeypatch.setattr(module, "_MOST_ROUNDS", rounds)
        D = ga.shortest_path_lengths(H, dtype=int)
        assert D[0, :].new().to_coo()[1].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    ("leaves", "tail", "rounds"),
    [(0, 40, 4), (200, 6, None), (200, 40, 8)],
    ids=["a path", "all but done", "with a long tail"],
)
@pytest.mark.parametrize("sources", [None, [0], [0, 1]])
def test_a_search_that_is_all_but_done_goes_on(monkeypatch, leaves, tail, rounds, sources):
    """SciPy's Dijkstra begins again, so it takes over later, or not at all."""
    G = nx.path_graph(tail + 1)
    G.add_edges_from((0, f"leaf {i}") for i in range(leaves))
    for i, (_, _, data) in enumerate(G.edges(data=True)):
        data["weight"] = 1.0 + i % 3
    H = ga.Graph.from_networkx(G, weight="weight")
    module = ga.algorithms.shortest_paths.weighted
    is_long, changed_over = module._is_long, []

    def spy(i, *args):
        if is_long(i, *args):
            changed_over.append(i)
            return True
        return False

    monkeypatch.setattr(module, "_MOST_ROUNDS", 4)
    monkeypatch.setattr(module, "_SMALL", 0)
    monkeypatch.setattr(module, "_is_long", spy)
    if sources is None:
        got = {0: dict(nx.single_source_dijkstra_path_length(H, 0))}
    else:
        D = ga.shortest_path_lengths(H, sources)
        got = {u: dict(H.vector_to_nodemap(D[i, :].new())) for i, u in enumerate(sources)}
    assert got == {u: nx.single_source_dijkstra_path_length(G, u) for u in got}
    assert changed_over == ([] if rounds is None else [rounds])


def test_a_small_graph_is_left_to_scipy_at_once(monkeypatch):
    """The rounds cost more than all of Dijkstra there, unless a weight or cutoff is not for it."""
    module = ga.algorithms.shortest_paths.weighted
    given = []
    dijkstra = module._dijkstra
    monkeypatch.setattr(module, "_dijkstra", lambda *a, **kw: given.append(1) or dijkstra(*a, **kw))
    G = ga.DiGraph.from_edges("abcx", "bcay", [1, 2, 3, 4])
    assert G.vector_to_nodemap(ga.distance_from(G, ["a"])) == {"a": 0, "b": 1, "c": 3}
    assert ga.distance_from(G, ["a"]).dtype == "INT64"
    assert ga.shortest_path_length(G, "a", "c") == 3
    assert ga.distance_from(G, []).nvals == 0
    assert ga.distance_from(G, ["a", "x"], cutoff=1).nvals == 3
    assert given
    given.clear()
    assert G.vector_to_nodemap(ga.distance_from(G, ["a"], cutoff=-1)) == {"a": 0}
    not_for_it = [([1, -2, 3, 4], -1), ([1, INF, 3, 4], INF), ([2**54 + 1, 2, 1, 1], 2**54 + 3)]
    for weights, want in not_for_it:
        G = ga.DiGraph.from_edges("abcx", "bcay", weights)
        got = G.vector_to_nodemap(ga.distance_from(G, ["a"]))
        assert got["c"] == want
    assert not given
    monkeypatch.setattr(module, "_SMALL", len(G) + G.matrix.nvals)
    ga.distance_from(ga.DiGraph.from_edges("abcx", "bcay", [1, 2, 3, 4]), ["a"])
    assert not given


def test_errors():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, -3), (2, 0, 1)])
    H = ga.DiGraph.from_networkx(G, weight="weight")
    calls = [
        lambda G: dict(nx.all_pairs_dijkstra_path_length(G)),
        lambda G: nx.single_source_dijkstra_path_length(G, 0),
        lambda G: nx.multi_source_dijkstra_path_length(G, [0, 1]),
        lambda G: nx.multi_source_dijkstra_path_length(G, []),
        lambda G: nx.multi_source_dijkstra_path_length(G, [0, "absent"]),
        lambda G: nx.single_source_dijkstra_path_length(G, "absent"),
        lambda G: nx.dijkstra_path_length(G, "absent", 0),
        lambda G: nx.dijkstra_path_length(G, "absent", "absent"),
    ]
    for call in calls:
        with pytest.raises((ValueError, nx.NodeNotFound)) as ours:
            call(H)
        with pytest.raises(type(ours.value)) as theirs:
            call(G)
        assert ours.value.args == theirs.value.args


@pytest.mark.parametrize(
    ("chunksize", "widths"),
    [("400 B", [10] * 6), ("80 B", [2] * 30), (4, [4] * 15), ("2 chunks", [30, 30]), (None, [60])],
)
def test_a_memory_size_counts_the_nodes_a_search_can_reach(monkeypatch, chunksize, widths):
    """12 paths of 5 nodes: 40 bytes of lengths for a source, not 480."""
    G = nx.disjoint_union_all([nx.path_graph(5)] * 12)
    for i, (_, _, data) in enumerate(G.edges(data=True)):
        data["weight"] = 1.0 + i % 3
    found, seen = ga.algorithms.shortest_path_lengths, []

    def spy(G, nodes=None, **kwargs):
        seen.append(len(nodes))
        return found(G, nodes, **kwargs)

    monkeypatch.setattr(ga.algorithms, "shortest_path_lengths", spy)
    for name, weight in [
        ("all_pairs_dijkstra_path_length", "weight"),
        ("all_pairs_bellman_ford_path_length", "weight"),
        ("all_pairs_shortest_path_length", None),
    ]:
        seen.clear()
        H = ga.Graph.from_networkx(G, weight=weight)
        got = dict(getattr(nx, name)(H, chunksize=chunksize, backend="graphblas"))
        want = dict(getattr(nx, name)(G))
        assert list(got) == list(want)
        assert got == want
        assert seen == widths


def test_many_small_components_make_one_batch():
    G = nx.disjoint_union_all([nx.path_graph(5)] * 12)
    H = ga.Graph.from_networkx(G, weight=None)
    distance_batches = ga.algorithms.shortest_paths._distance_batches
    size = distance_batches._BYTES_PER_PAIR * 5 * 60
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(distance_batches, "_BATCH_BUDGET", size)
        assert [len(ids) for ids, _ in distance_batches.distance_batches(H)] == [60]
        patch.setattr(distance_batches, "_BATCH_BUDGET", size // 6)
        assert [len(ids) for ids, _ in distance_batches.distance_batches(H)] == [10] * 6


@pytest.mark.parametrize(
    "name", ["all_pairs_dijkstra_path_length", "all_pairs_shortest_path_length"]
)
def test_no_nodes_and_one(name):
    for n in range(2):
        H = ga.Graph.from_networkx(nx.empty_graph(n), weight=None)
        assert dict(getattr(nx, name)(H, backend="graphblas")) == {i: {i: 0} for i in range(n)}
