import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix, monoid

# not re-exported at NetworkX's top level
from networkx.algorithms.community import community_utils, quality

import graphblas_algorithms as ga
from graphblas_algorithms import algorithms, nxapi

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

SHAPES = {
    "path": lambda: nx.path_graph(4),
    "a self-loop": lambda: nx.Graph([(0, 0), (0, 1), (1, 2), (2, 3)]),
    "two self-loops": lambda: nx.Graph([(0, 0), (3, 3), (0, 1), (1, 2), (2, 3)]),
    "disconnected": lambda: nx.Graph([(0, 1), (2, 3)]),
    "directed": lambda: nx.path_graph(4, create_using=nx.DiGraph),
    "directed, a self-loop": lambda: nx.DiGraph([(0, 0), (0, 1), (1, 2), (2, 3)]),
}


INTER = ["inter_community_edges", "inter_community_non_edges"]


@pytest.mark.parametrize("name", [*INTER, "intra_community_edges"])
@pytest.mark.parametrize("make", SHAPES.values(), ids=SHAPES)
def test_community_edge_counts_follow_networkx(make, name):
    """An undirected edge or pair is counted once, and a self-loop in its block."""
    func = getattr(quality, name)
    partition = [{0, 1}, {2, 3}]
    assert func(make(), partition, backend="graphblas") == func(make(), partition)


def _outcome(func, *args, **kwargs):
    """The answer, or the exception's type and message."""
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)


@pytest.mark.parametrize(
    "partition",
    [
        lambda: [{0, 1}, {2}],
        lambda: [{0}, {1}, {2}],
        lambda: [{0, 1, 2}],
        lambda: [{0, 1}],
        lambda: [{0}, {1}],
        lambda: [{0, 1}, {1, 2}],
        lambda: [[0, 0], [1, 2]],
        lambda: [{0, 1}, {2, "absent"}],
        lambda: [{"a"}, {"b"}],
        list,
    ],
    ids=[
        "a partition",
        "a block per node",
        "one block",
        "a node left out",
        "two blocks, a node left out",
        "overlapping blocks",
        "a node twice in a block",
        "a block naming an absent node",
        "only absent nodes",
        "no blocks",
    ],
)
@pytest.mark.parametrize("make", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("name", INTER)
def test_inter_community_counts_follow_networkx(name, make, partition):
    """The graph is restricted to the union of the blocks, which must then be a partition."""
    func = getattr(quality, name)
    triangle = [(0, 1), (1, 2), (2, 0)]
    expected = _outcome(func, make(triangle), partition())
    assert _outcome(func, make(triangle), partition(), backend="graphblas") == expected


# How NetworkX's `quotient_graph` reads a `partition` that is no list of sets.
PARTITION_SHAPES = {
    "a tuple of frozensets": (lambda: (frozenset({0, 1}), frozenset({2, 3, 4})), True),
    "lists": (lambda: [[0, 1], [2, 3, 4]], True),
    "a dict's values": (lambda: {"a": {0, 1}, "b": {2, 3, 4}}, True),
    "a dict naming a node as a block": (lambda: {0: {1, 2}, 3: {0, 4}}, True),
    "a dict, its values not a partition": (lambda: {0: {0, 1}, 1: {1, 2, 3, 4}}, True),
    "dict values": ({"a": {0, 1}, "b": {2, 3, 4}}.values, True),
    "a set of frozensets": (lambda: {frozenset({0, 1}), frozenset({2, 3, 4})}, True),
    "strings as blocks": (lambda: ["ab", "cd"], True),
    "a generator": (lambda: (block for block in [{0, 1}, {2, 3, 4}]), False),
    "an iterator": (lambda: iter([{0, 1}, {2, 3, 4}]), False),
    "an iterator of absent nodes": (lambda: iter([{9}]), False),
    "an iterator of empty blocks": (lambda: iter([set(), set()]), False),
    "a relation": (lambda: lambda u, v: (u in {0, 1, "a", "b"}) == (v in {0, 1, "a", "b"}), False),
    "a block of unhashable members": (lambda: [[{0}], [2]], True),
    "a block that is not iterable": (lambda: [{0, 1}, 2], True),
    "a block without a length": (lambda: [{0, 1}, (n for n in [2, 3, 4])], True),
    # NetworkX counts the graph's nodes among the blocks' before it asks for their lengths.
    "a block without a length, of an absent node": (lambda: [{0, 1}, (n for n in [9])], True),
}


@pytest.mark.parametrize("make", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("shape", PARTITION_SHAPES)
@pytest.mark.parametrize("name", INTER)
def test_a_partition_is_read_as_networkx_reads_it(name, shape, make):
    """A dict's blocks are its values. A relation, or an iterator, is left to NetworkX."""
    func = getattr(quality, name)
    partition, served = PARTITION_SHAPES[shape]
    graph = make([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2), (1, 1)])
    if shape == "strings as blocks":
        graph = nx.relabel_nodes(graph, dict(enumerate("abcde")))
    expected = _outcome(func, graph, partition())
    with nx.config(fallback_to_nx=False), nx.config.backend_priority(algos=["graphblas"]):
        assert _outcome(func, graph, partition()) == expected
    from graphblas_algorithms.interface import Dispatcher

    assert (Dispatcher.can_run(name, (graph, partition()), {}) is True) == served
    if served:
        assert _outcome(func, graph, partition(), backend="graphblas") == expected


def _random_partition_case(seed):
    """A graph, with self-loops and isolated nodes, and a partition of some or all its nodes."""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([0, 1, 2, 3, 5, 8, 20, 50]))
    p = float(rng.choice([0.0, 0.1, 0.3, 0.7, 1.0]))
    G = nx.gnp_random_graph(n, p, seed=seed, directed=bool(seed % 2))
    G.add_edges_from((v, v) for v in G if rng.random() < 0.2)
    if seed % 3 == 0:
        G = nx.relabel_nodes(G, {v: f"n{v}" for v in G if v % 2})
    nodes = list(G)
    held = [v for v in nodes if rng.random() < 0.8] if seed % 4 == 0 else nodes
    k = int(rng.integers(1, len(held) + 2)) if held else int(rng.integers(0, 2))
    labels = rng.integers(0, k, len(held)) if k else []
    blocks = [{v for v, label in zip(held, labels, strict=True) if label == b} for b in range(k)]
    container = seed % 5
    if container == 1:
        blocks = [sorted(block, key=str) for block in blocks]
    elif container == 2:
        blocks = tuple(map(frozenset, blocks))
    elif container == 3:
        blocks = {f"b{b}": block for b, block in enumerate(blocks)}
    return G, blocks


@pytest.mark.parametrize("seed", range(330))
def test_random_graphs_and_partitions_follow_networkx(seed):
    G, partition = _random_partition_case(seed)
    for name in INTER:
        func = getattr(quality, name)
        expected = func(G, partition)
        got = func(G, partition, backend="graphblas")
        assert type(got) is int
        assert got == expected, name


@pytest.mark.parametrize("directed", [False, True])
def test_non_edges_count_every_pair_across(directed):
    """No edges: every pair of nodes in different blocks, once a pair or once each way."""
    G = nx.empty_graph(10, create_using=nx.DiGraph if directed else nx.Graph)
    partition = [set(range(3)), set(range(3, 7)), {7}, {8, 9}]
    pairs = 3 * 4 + 3 * 1 + 3 * 2 + 4 * 1 + 4 * 2 + 1 * 2
    expected = 2 * pairs if directed else pairs
    assert quality.inter_community_non_edges(G, partition, backend="graphblas") == expected
    assert quality.inter_community_non_edges(G, partition) == expected
    G.add_edges_from([(0, 3), (3, 0), (7, 8), (0, 1), (9, 9)])
    expected -= 3 if directed else 2
    assert quality.inter_community_non_edges(G, partition, backend="graphblas") == expected
    assert quality.inter_community_non_edges(G, partition) == expected


def backend(G, **kwargs):
    return (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G, **kwargs)


def _weighted(cls, edges):
    G = cls()
    G.add_weighted_edges_from(edges)
    return G


def _partitioned():
    """Graphs and a partition of their nodes, each with degrees that add up to more than 0."""
    loops = nx.Graph([(0, 0), (0, 1), (1, 2), (2, 3), (3, 3)])
    loops.add_node(9)
    signs = _weighted(nx.Graph, [(0, 1, 2.5), (1, 2, -1.0), (2, 0, 0.0), (2, 2, 4), (1, 3, 3)])
    signs.add_weighted_edges_from([(3, 4, 0.5)])
    # NetworkX reads a missing weight as 1
    some_bare = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    some_bare.add_weighted_edges_from([(0, 1, 7), (2, 3, 0.25)])
    flags = nx.Graph([(0, 1, {"weight": True}), (1, 2, {"weight": False})])
    flags.add_edges_from([(2, 2, {"weight": True}), (2, 3, {"weight": True})])
    karate = nx.karate_club_graph()  # integer weights
    clubs = [
        {v for v, club in karate.nodes(data="club") if club == name}
        for name in ("Mr. Hi", "Officer")
    ]
    directed = _weighted(nx.DiGraph, [(0, 1, 2.0), (1, 0, 0.5), (1, 2, 1.0), (2, 2, 3.0)])
    directed.add_weighted_edges_from([(3, 2, -1.0), (3, 4, 1.5), (4, 3, 1.5)])
    rng = np.random.default_rng(14)
    gnp = nx.gnp_random_graph(200, 0.05, seed=1, directed=True)
    nx.set_edge_attributes(gnp, {e: float(rng.integers(1, 5)) for e in gnp.edges}, "weight")
    labels = rng.integers(0, 7, len(gnp))
    strings = nx.Graph([("a", "b"), ("b", "c"), ("c", "d"), ("c", "e")])
    # degree sums past about 3e9, whose squares overflow 64-bit integers, and totals past 2**63
    large = nx.path_graph(11)
    nx.set_edge_attributes(large, 2**31, "weight")
    one_way = nx.path_graph(11, create_using=nx.DiGraph)
    nx.set_edge_attributes(one_way, 2**31, "weight")
    halves = [set(range(6)), set(range(6, 11))]
    heavy = nx.path_graph(5)
    heavy.add_edges_from([(0, 0), (4, 4)])
    nx.set_edge_attributes(heavy, 2**62, "weight")
    heavy_one_way = nx.path_graph(5, create_using=nx.DiGraph)
    nx.set_edge_attributes(heavy_one_way, 2**62, "weight")
    return {
        "barbell, its two halves": (nx.barbell_graph(3, 0), [{0, 1, 2}, {3, 4, 5}]),
        "barbell, mixed halves": (nx.barbell_graph(3, 0), [{0, 1, 4}, {2, 3, 5}]),
        "self-loops and an isolated node": (loops, [{0, 1}, {2, 3, 9}]),
        "zero, negative and self-loop weights": (signs, [{0, 1}, {2}, {3, 4}]),
        "some edges without a weight": (some_bare, [{0, 1}, {2, 3}]),
        "boolean weights": (flags, [{0, 1}, {2, 3}]),
        "string keys": (strings, [{"a", "b"}, {"c", "d", "e"}]),
        "an empty community": (nx.path_graph(4), [{0, 1, 2, 3}, set()]),
        "a community per node": (karate, [{v} for v in karate]),
        "one community": (karate, [set(karate)]),
        "karate, its two clubs": (karate, clubs),
        "directed, reciprocal weights and a self-loop": (directed, [{0, 1}, {2, 3, 4}]),
        "directed, a self-loop": (nx.DiGraph([(2, 1), (2, 3), (3, 4), (4, 4)]), [{1, 2}, {3, 4}]),
        "integer weights past 2**31": (large, halves),
        "complex weights": (
            _weighted(nx.Graph, [(0, 1, 1 + 2j), (1, 2, 3), (2, 3, 1j)]),
            [{0, 1}, {2, 3}],
        ),
        "directed, integer weights past 2**31": (one_way, halves),
        "integer weights adding up past 2**63": (heavy, [{0, 1, 2}, {3, 4}]),
        "directed, integer weights adding up past 2**63": (heavy_one_way, [{0, 1, 2}, {3, 4}]),
        "directed gnp, weighted": (
            gnp,
            [set(np.flatnonzero(labels == i).tolist()) for i in range(7)],
        ),
    }


PARTITIONED = list(_partitioned())


@pytest.mark.parametrize("resolution", [1, 0.3, 2.5])
@pytest.mark.parametrize("weight", ["weight", None, "absent"])
@pytest.mark.parametrize("name", PARTITIONED)
def test_modularity_follows_networkx(name, weight, resolution):
    G, partition = _partitioned()[name]
    expected = quality.modularity(G, partition, weight=weight, resolution=resolution)
    for H in (G, backend(G, weight="weight")):
        rv = quality.modularity(H, partition, weight, resolution, backend="graphblas")
        assert rv == pytest.approx(expected, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("name", PARTITIONED)
def test_partition_quality_follows_networkx(name):
    G, partition = _partitioned()[name]
    expected = quality.partition_quality(G, partition)
    for H in (G, backend(G, weight="weight")):
        assert quality.partition_quality(H, partition, backend="graphblas") == pytest.approx(
            expected, rel=1e-12
        )


@pytest.mark.parametrize(
    ("G", "partition"),
    [(nx.empty_graph(3), [{0, 1}, {2}]), (nx.Graph([(0, 0)]), [{0}])],
    ids=["no edges", "one node"],
)
def test_partition_quality_divides_by_zero_as_networkx_does(G, partition):
    expected = _outcome(quality.partition_quality, G, partition)
    assert _outcome(quality.partition_quality, G, partition, backend="graphblas") == expected


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("seed", range(30))
def test_random_partitions_follow_networkx(seed, directed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 41))
    G = nx.gnm_random_graph(n, int(rng.integers(1, 3 * n)), seed=seed, directed=directed)
    G.add_edges_from((v, v) for v in rng.choice(n, int(rng.integers(0, 3)), replace=False))
    nx.set_edge_attributes(G, {e: float(rng.integers(1, 6)) for e in G.edges}, "weight")
    labels = rng.integers(0, int(rng.integers(1, 7)), n)
    partition = [set(np.flatnonzero(labels == i).tolist()) for i in range(labels.max() + 2)]
    resolution = float(rng.uniform(0, 3))
    for weight in ("weight", None):
        expected = quality.modularity(G, partition, weight=weight, resolution=resolution)
        rv = quality.modularity(G, partition, weight, resolution, backend="graphblas")
        assert rv == pytest.approx(expected, rel=1e-12, abs=1e-15)
    expected = quality.partition_quality(G, partition)
    assert quality.partition_quality(G, partition, backend="graphblas") == pytest.approx(expected)


@pytest.mark.parametrize("name", ["karate, its two clubs", "directed gnp, weighted"])
def test_modularity_without_a_weight_counts_each_edge_once(name):
    """Even on a backend graph that holds values it does not attribute to a weight."""
    G, partition = _partitioned()[name]
    weighted = backend(G, weight="weight")
    A = weighted._A
    assert A.reduce_scalar().get(0) != A.nvals
    H = type(weighted)(A, key_to_id=weighted._key_to_id)
    expected = quality.modularity(G, partition, weight=None)
    assert quality.modularity(H, partition, weight=None) == pytest.approx(expected)
    if not G.is_directed():  # the partition read as a cover
        rv = nxapi.community.overlapping_modularity(H, partition, weight=None)
        assert rv == pytest.approx(expected)


def test_modularity_adds_boolean_values_as_numbers():
    G, partition = _partitioned()["boolean weights"]
    weighted = backend(G, weight="weight")
    A = weighted._A.dup(dtype=bool)
    assert A.nvals > A.reduce_scalar(monoid.plus[int]).get(0)  # a False entry
    H = ga.Graph(A, key_to_id=weighted._key_to_id, weight="weight")
    assert quality.modularity(H, partition) == pytest.approx(quality.modularity(G, partition))


def test_modularity_reads_communities_given_as_an_iterator():
    G, partition = _partitioned()["karate, its two clubs"]
    expected = quality.modularity(G, partition)
    assert quality.modularity(G, iter(partition), backend="graphblas") == pytest.approx(expected)


def test_a_cached_conversion_is_read_with_the_weight_each_call_asks_for():
    G, partition = _partitioned()["zero, negative and self-loop weights"]
    for weight in [None, "weight", None, "absent", "weight"]:
        expected = quality.modularity(G, partition, weight=weight)
        assert quality.modularity(G, partition, weight, backend="graphblas") == pytest.approx(
            expected
        )


@pytest.mark.parametrize(
    "G",
    [
        nx.Graph(),
        nx.empty_graph(3),
        _weighted(nx.Graph, [(0, 1, 1.0), (1, 2, -1.0)]),
        _weighted(nx.DiGraph, [(0, 1, 2.0), (1, 2, -2.0)]),
    ],
    ids=["no nodes", "no edges", "weights that cancel", "directed, weights that cancel"],
)
def test_modularity_is_0_when_the_degrees_add_up_to_0(G):
    """NetworkX 3.7's answer, the integer 0; NetworkX 3.6 divides by zero."""
    rv = quality.modularity(G, [set(G)], backend="graphblas")
    assert rv == 0
    assert isinstance(rv, int)


COMMUNITIES = {
    "a partition": lambda: [{0, 1}, {2}],
    "lists": lambda: [[0, 1], [2]],
    "a tuple of tuples": lambda: ((0, 1), (2,)),
    "a generator of sets": lambda: (block for block in [{0}, {1, 2}]),
    "an empty block": lambda: [{0, 1, 2}, set()],
    "a node left out": lambda: [{0, 1}],
    "overlapping blocks": lambda: [{0, 1}, {1, 2}],
    "a node twice in a block": lambda: [[0, 0, 1], [2]],
    "a block naming an absent node": lambda: [{0, 1}, {2, "absent"}],
    "an unhashable member": lambda: [{0, 1}, [2, [3]]],
    "only absent nodes": lambda: [{"a"}, {"b"}],
    "no blocks": list,
    "an iterator for a block": lambda: [iter([0, 1]), {2}],
    "an iterator with an absent member": lambda: [iter([0, "absent", 1]), {2}],
}
PARTITIONS = ["a partition", "lists", "a tuple of tuples", "a generator of sets", "an empty block"]
NOT_PARTITIONS = [name for name in COMMUNITIES if name not in PARTITIONS]
TRIANGLE = [(0, 1), (1, 2), (2, 0)]


@pytest.mark.parametrize("make", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("name", COMMUNITIES)
def test_is_partition_follows_networkx(name, make):
    func = community_utils.is_partition
    expected = _outcome(func, make(TRIANGLE), COMMUNITIES[name]())
    assert _outcome(func, make(TRIANGLE), COMMUNITIES[name](), backend="graphblas") == expected
    assert _outcome(func, backend(make(TRIANGLE)), COMMUNITIES[name]()) == expected


@pytest.mark.parametrize("make", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("name", NOT_PARTITIONS)
def test_modularity_refuses_what_is_not_a_partition(name, make):
    """As NetworkX does, with the same message up to the graph, which is described differently."""

    def refusal(*args, **kwargs):
        kind, message = _outcome(quality.modularity, make(TRIANGLE), COMMUNITIES[name](), **kwargs)
        return kind, message.split(" of the graph ")[0]

    assert refusal(backend="graphblas") == refusal()


@pytest.mark.parametrize("name", NOT_PARTITIONS)
def test_partition_quality_refuses_what_is_not_a_partition(name):
    """NetworkX checks before it dispatches; a direct call is checked the same way."""
    expected = _outcome(quality.partition_quality, nx.Graph(TRIANGLE), COMMUNITIES[name]())
    rv = _outcome(nxapi.community.partition_quality, nx.Graph(TRIANGLE), COMMUNITIES[name]())
    assert rv == expected


def test_the_partition_kernel_counts_a_node_named_twice():
    G = ga.Graph.from_networkx(nx.path_graph(3))
    once = Matrix.from_coo([0, 1, 2], [0, 0, 1], [1, 1, 1], nrows=3, ncols=2)
    twice = Matrix.from_coo([0, 1, 2], [0, 0, 1], [2, 1, 1], nrows=3, ncols=2)
    assert algorithms.is_partition(G, once)
    assert not algorithms.is_partition(G, twice)


# NetworkX 3.7 adds these two; on an older one there is nothing to compare them with.
needs_networkx_37 = pytest.mark.skipif(
    not hasattr(quality, "overlapping_modularity"),
    reason="NetworkX before 3.7 has no overlapping_modularity or is_cover",
)


def _covered():
    """Undirected graphs and a cover of their nodes."""
    rng = np.random.default_rng(37)
    karate = nx.karate_club_graph()
    blocks = [set() for _ in range(5)]
    for v in karate:
        for i in rng.choice(5, int(rng.integers(1, 4)), replace=False):
            blocks[i].add(v)
    loops = nx.Graph([(0, 0), (0, 1), (1, 2), (2, 3), (3, 3)])
    loops.add_node(9)
    signs = _weighted(nx.Graph, [(0, 1, 2.5), (1, 2, -1.0), (2, 0, 0.0), (2, 2, 4), (1, 3, 3)])
    signs.add_weighted_edges_from([(3, 4, 0.5)])
    strings = nx.Graph([("a", "b"), ("b", "c"), ("c", "d"), ("c", "e")])
    return {
        "a triangle, two blocks sharing a node": (nx.cycle_graph(3), [{0, 1}, {1, 2}]),
        "a triangle, every pair": (nx.cycle_graph(3), [{0, 1}, {1, 2}, {0, 2}]),
        "a weighted triangle": (
            _weighted(nx.Graph, [(0, 1, 2), (1, 2, 3), (0, 2, 1)]),
            [{0, 1}, {1, 2}],
        ),
        "barbell, sharing the bridge": (nx.barbell_graph(3, 0), [{0, 1, 2, 3}, {2, 3, 4, 5}]),
        "barbell, a partition": (nx.barbell_graph(3, 0), [{0, 1, 2}, {3, 4, 5}]),
        "self-loops on shared nodes": (loops, [{0, 1, 2}, {2, 3, 9}, {0, 3}]),
        "zero, negative and self-loop weights": (signs, [{0, 1, 2}, {2, 3, 4}, {1, 3}]),
        "string keys": (strings, [{"a", "b", "c"}, {"c", "d", "e"}]),
        "a node twice in a block": (nx.cycle_graph(3), [[0, 1, 1], [1, 2]]),
        "a self-loop on a shared node": (nx.Graph([(0, 1), (1, 1)]), [{0, 1}, {1}]),
        "an empty block": (nx.path_graph(4), [{0, 1, 2, 3}, set(), {1, 2}]),
        "one block": (karate, [set(karate)]),
        "karate, up to three blocks a node": (karate, blocks),
    }


COVERED = list(_covered())


@needs_networkx_37
@pytest.mark.parametrize("resolution", [1, 0.3, 2.5])
@pytest.mark.parametrize("weight", ["weight", None, "absent"])
@pytest.mark.parametrize("name", COVERED)
def test_overlapping_modularity_follows_networkx(name, weight, resolution):
    G, cover = _covered()[name]
    kwargs = {"weight": weight, "resolution": resolution}
    expected = quality.overlapping_modularity(G, cover, **kwargs)
    for H in (G, backend(G, weight="weight")):
        rv = quality.overlapping_modularity(H, cover, backend="graphblas", **kwargs)
        assert rv == pytest.approx(expected, rel=1e-12, abs=1e-15)


@needs_networkx_37
@pytest.mark.parametrize("seed", range(20))
def test_random_covers_follow_networkx(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 41))
    G = nx.gnm_random_graph(n, int(rng.integers(1, 3 * n)), seed=seed)
    G.add_edges_from((v, v) for v in rng.choice(n, int(rng.integers(0, 3)), replace=False))
    nx.set_edge_attributes(G, {e: float(rng.integers(1, 6)) for e in G.edges}, "weight")
    k = int(rng.integers(1, 7))
    cover = [[] for _ in range(k)]
    for v in G:
        for i in rng.choice(k, int(rng.integers(1, k + 1)), replace=False):
            cover[i].append(v)
    resolution = float(rng.uniform(0, 3))
    for weight in ("weight", None):
        kwargs = {"weight": weight, "resolution": resolution}
        expected = quality.overlapping_modularity(G, cover, **kwargs)
        rv = quality.overlapping_modularity(G, cover, backend="graphblas", **kwargs)
        assert rv == pytest.approx(expected, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("weight", ["weight", None])
@pytest.mark.parametrize("name", [name for name in PARTITIONED if not name.startswith("directed")])
def test_overlapping_modularity_of_a_partition_is_its_modularity(name, weight):
    G, partition = _partitioned()[name]
    community = nxapi.community
    expected = community.modularity(G, partition, weight=weight)
    rv = community.overlapping_modularity(G, partition, weight=weight)
    assert rv == pytest.approx(expected, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("a triangle, two blocks sharing a node", -1 / 6),
        ("a triangle, every pair", -1 / 12),
        ("a weighted triangle", -25 / 288),
        ("a node twice in a block", -14 / 81),
        ("a self-loop on a shared node", -1 / 32),
        ("one block", 0.0),
    ],
)
def test_overlapping_modularity_by_hand(name, expected):
    """Values worked out from Shen et al.'s definition."""
    G, cover = _covered()[name]
    assert nxapi.community.overlapping_modularity(G, cover) == pytest.approx(expected)


def test_a_member_that_is_not_a_node_is_left_out_of_a_cover():
    """As `is_cover` leaves it out; NetworkX 3.7's overlapping_modularity raises KeyError."""
    G = nx.barbell_graph(3, 0)
    func = nxapi.community.overlapping_modularity
    assert func(G, [{0, 1, 2, 3, "absent"}, {2, 3, 4, 5}]) == func(G, [{0, 1, 2, 3}, {2, 3, 4, 5}])


@pytest.mark.parametrize(
    "G",
    [nx.Graph(), nx.empty_graph(3), _weighted(nx.Graph, [(0, 1, 1.0), (1, 2, -1.0)])],
    ids=["no nodes", "no edges", "weights that cancel"],
)
def test_overlapping_modularity_is_0_when_the_degrees_add_up_to_0(G):
    rv = nxapi.community.overlapping_modularity(G, [set(G)] if len(G) else [])
    assert rv == 0
    assert isinstance(rv, float)


def test_overlapping_modularity_refuses_what_does_not_cover_the_graph():
    with pytest.raises(nx.NetworkXError, match="not a valid cover"):
        nxapi.community.overlapping_modularity(nx.path_graph(4), [{0, 1}, {2, "absent"}])


def test_overlapping_modularity_refuses_a_directed_graph():
    with pytest.raises(nx.NetworkXNotImplemented):
        nxapi.community.overlapping_modularity(nx.DiGraph([(0, 1)]), [{0, 1}])


@needs_networkx_37
@pytest.mark.parametrize(
    "communities", [[{0, 1}], [], [{0, 1}, {"a"}]], ids=["short", "none", "absent"]
)
def test_overlapping_modularity_refuses_what_is_not_a_cover(communities):
    G = nx.path_graph(4)
    expected = _outcome(quality.overlapping_modularity, G, communities)
    assert _outcome(quality.overlapping_modularity, G, communities, backend="graphblas") == expected


COVERS = {
    "a partition": lambda: [{0, 1}, {2}],
    "overlapping blocks": lambda: [{0, 1}, {1, 2}],
    "a node in every block": lambda: [{0, 1, 2}, {1, 2}, {2}],
    "a tuple of frozensets": lambda: (frozenset({0, 1}), frozenset({2})),
    "an iterator of blocks": lambda: iter([{0, 1}, {1, 2}]),
    "a node twice in a block": lambda: [[0, 0, 1], [2]],
    "an absent node too": lambda: [{0, 1, 2}, {"absent"}],
    "an unhashable member": lambda: [{0, 1}, [2, [3]]],
    "an iterator for a block": lambda: [iter([0, 1]), {2}],
    "an iterator with an absent member": lambda: [iter([0, "absent", 1]), {2}],
    "a node left out": lambda: [{0, 1}],
    "only absent nodes": lambda: [{"a"}, {"b"}],
    "no blocks": list,
}
NOT_COVERS = ["a node left out", "only absent nodes", "no blocks"]


@needs_networkx_37
@pytest.mark.parametrize("make", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("name", COVERS)
def test_is_cover_follows_networkx(name, make):
    func = community_utils.is_cover
    expected = _outcome(func, make(TRIANGLE), COVERS[name]())
    assert _outcome(func, make(TRIANGLE), COVERS[name](), backend="graphblas") == expected
    assert _outcome(func, backend(make(TRIANGLE)), COVERS[name]()) == expected


@pytest.mark.parametrize("name", COVERS)
def test_is_cover_asks_that_every_node_be_named(name):
    assert nxapi.community.is_cover(nx.Graph(TRIANGLE), COVERS[name]()) == (name not in NOT_COVERS)
