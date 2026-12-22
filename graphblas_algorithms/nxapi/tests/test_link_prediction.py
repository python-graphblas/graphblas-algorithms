import itertools

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

# Each name with the arguments after `ebunch` it is called with.
CALLS = {
    "jaccard_coefficient": {},
    "resource_allocation_index": {},
    "adamic_adar_index": {},
    "preferential_attachment": {},
    "common_neighbor_centrality": {},
    "common_neighbor_centrality, alpha=1": {"alpha": 1},
    "common_neighbor_centrality, alpha=0.5": {"alpha": np.float64(0.5)},
}


def _run(call, G, ebunch, **kwargs):
    """The scores by pair, with every non-edge's pair unordered, or the type of an error."""
    func = getattr(nx, call.split(",")[0])
    try:
        triples = list(func(G, ebunch, **CALLS[call], **kwargs))
    except Exception as exc:
        return type(exc)
    if ebunch is None:
        scores = {frozenset((u, v)): p for u, v, p in triples}
        assert len(scores) == len(triples)
        return scores
    return [(u, v) for u, v, _ in triples], [p for *_, p in triples]


def assert_same(call, G, ebunch):
    expected = _run(call, G, ebunch)
    result = _run(call, G, ebunch, backend="graphblas")
    if isinstance(expected, tuple):
        assert result[0] == expected[0]
        assert result[1] == pytest.approx(expected[1])
    else:
        assert result == (expected if isinstance(expected, type) else pytest.approx(expected))


def _graphs():
    loops = nx.Graph([(0, 1), (1, 2), (2, 2), (0, 2), (3, 2)])
    loops.add_node(9)
    # a leaf whose neighbor paired with itself has a common neighbor of degree 1
    path = nx.path_graph(4)
    pieces = nx.Graph([(0, 1), (1, 2), (3, 4)])
    pieces.add_node(5)
    mixed = nx.Graph()
    mixed.add_nodes_from(["a", 1, (1, "x"), 2.5, "b"])
    mixed.add_edges_from([("a", 1), (1, (1, "x")), ((1, "x"), 2.5), ("a", (1, "x"))])
    weighted = nx.Graph()
    weighted.add_weighted_edges_from([(0, 1, 5), (1, 2, 7.5), (0, 2, -1), (2, 3, 0)])
    weighted.add_edge(3, 3, weight=2)
    shuffled = nx.relabel_nodes(nx.cycle_graph(7), {i: 10 * ((3 * i) % 7) + 5 for i in range(7)})
    shuffled.add_edge(5, 45)
    single = nx.Graph()
    single.add_node(0)
    looped = nx.Graph([(0, 0)])
    return {
        "self-loops and an isolated node": loops,
        "path": path,
        "two pieces and an isolated node": pieces,
        "mixed keys": mixed,
        "weighted": weighted,
        "shuffled integer keys": shuffled,
        "star": nx.star_graph(4),
        "complete": nx.complete_graph(5),
        "edgeless": nx.empty_graph(3),
        "single node": single,
        "single node with a self-loop": looped,
    }


GRAPHS = _graphs()


def _ebunches(G):
    nodes = list(G)
    distinct = [(u, v) for u, v in itertools.permutations(nodes, 2)]
    return {
        "every non-edge": None,
        "distinct pairs both ways, then again": distinct + distinct[::-1],
        "every pair, self-pairs included": list(itertools.product(nodes, repeat=2)),
        "self-pairs alone": [(u, u) for u in nodes],
        "no pairs": [],
    }


_CASES = [(graph, which) for graph, G in GRAPHS.items() for which in _ebunches(G)]


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize(("graph", "which"), _CASES, ids=[f"{g}-{w}" for g, w in _CASES])
def test_predictions_follow_networkx(call, graph, which):
    G = GRAPHS[graph]
    assert_same(call, G, _ebunches(G)[which])


def _random_case(seed):
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(200, 0.03, seed=seed)
    G.add_edges_from((u, u) for u in rng.choice(200, 10, replace=False).tolist())
    G.add_nodes_from(range(200, 210))
    nodes = np.array(list(G))
    pairs = rng.choice(nodes, (2000, 2)).tolist()
    pairs += pairs[:100]
    return G, [tuple(pair) for pair in pairs if pair[0] != pair[1]]


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("seed", [1, 2])
def test_random_graphs_follow_networkx(call, seed):
    G, pairs = _random_case(seed)
    assert_same(call, G, pairs)
    assert_same(call, G, None)


@pytest.mark.parametrize("call", CALLS)
def test_the_null_graph(call):
    for ebunch in (None, [], [(0, 1)]):
        assert_same(call, nx.Graph(), ebunch)


_INVALID = {
    "u absent": [(0, 1), (7, 1)],
    "v absent": [(0, 1), (1, 7)],
    "both absent": [(8, 7)],
    "absent late in a long list": [(0, 1)] * 1000 + [(0, 7)],
    "three nodes in a pair": [(0, 1), (0, 1, 2)],
    "one node in a pair": [(0, 1), (0,)],
    "a node for a pair": [(0, 1), 0],
    "an unhashable node": [(0, 1), ([0], 1)],
    "absent before malformed": [(0, 7), (0, 1, 2)],
    "malformed before absent": [(0, 1, 2), (0, 7)],
    "not iterable": 3,
}


@pytest.mark.parametrize("which", _INVALID)
def test_ebunch_is_checked_on_the_call(which):
    G = nx.path_graph(4)
    ebunch = _INVALID[which]
    with pytest.raises((nx.NodeNotFound, TypeError, ValueError)) as expected:
        nx.jaccard_coefficient(G, ebunch)
    with pytest.raises(expected.type):
        nx.jaccard_coefficient(G, ebunch, backend="graphblas")


@pytest.mark.parametrize(
    "container",
    [
        ((0, 2), (1, 3)),
        {(0, 2), (1, 3), (2, 0)},
        [[0, 2], [1, 3]],
        {0: 2, 1: 3}.items(),
        np.array([[0, 2], [1, 3]]),
    ],
    ids=["tuple", "set", "lists for pairs", "dict items", "array"],
)
def test_ebunch_containers(container):
    assert_same("jaccard_coefficient", nx.path_graph(4), container)


@pytest.mark.parametrize("call", CALLS)
def test_an_iterator_is_scored(call):
    """NetworkX reads `ebunch` twice, so an iterator is used up by the check and scores nothing."""
    G = nx.path_graph(4)
    pairs = [(0, 2), (1, 3)]
    result = _run(call, G, iter(pairs), backend="graphblas")
    assert result == _run(call, G, pairs, backend="graphblas")
    assert result[0] == pairs


def test_ccpa_reads_distances_from_the_end_with_fewer_nodes():
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (5, 6)])
    fans = [(u, 4) for u in range(7)] + [(6, 0), (2, 6)]
    for ebunch in (fans, [(v, u) for u, v in fans]):
        assert_same("common_neighbor_centrality", G, ebunch)


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("cls", [nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph])
def test_directed_and_multigraphs_are_refused(call, cls):
    G = cls([(0, 1), (1, 2)])
    with pytest.raises(nx.NetworkXNotImplemented):
        getattr(nxapi, call.split(",")[0])(G, [(0, 2)], **CALLS[call])


@pytest.mark.parametrize("call", CALLS)
def test_a_weighted_conversion_in_the_cache_is_read_for_its_structure(call):
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 5), (1, 2, 0.5), (0, 2, 3), (2, 3, 2), (3, 3, 4)])
    expected = _run(call, G, [(0, 3), (1, 3), (0, 1)])
    with nx.config(cache_converted_graphs=True):
        nx.pagerank(G, backend="graphblas")  # converts and caches with the weights
        assert _run(call, G, [(0, 3), (1, 3), (0, 1)], backend="graphblas") == expected


COMMUNITY_CALLS = [
    (nx.cn_soundarajan_hopcroft, {}),
    (nx.ra_index_soundarajan_hopcroft, {}),
    (nx.within_inter_cluster, {}),
    (nx.within_inter_cluster, {"delta": 0.5}),
]


@pytest.mark.parametrize(("func", "kwargs"), COMMUNITY_CALLS)
def test_communities_follow_networkx(func, kwargs):
    G, pairs = _random_case(3)
    nx.set_node_attributes(G, {node: "abc"[node % 3] for node in G}, "side")
    H = ga.Graph.from_networkx(G, node_attrs="side")
    expected = list(func(G, pairs, community="side", **kwargs))
    assert any(score for *_, score in expected)
    for result in [
        func(H, pairs, community="side", **kwargs),
        func(G, pairs, community="side", **kwargs, backend="graphblas"),
        getattr(nxapi, func.__name__)(G, pairs, community="side", **kwargs),
    ]:
        assert [score for *_, score in result] == pytest.approx([p for *_, p in expected])
    expected = {frozenset((u, v)): p for u, v, p in func(G, community="side", **kwargs)}
    result = {frozenset((u, v)): p for u, v, p in func(H, community="side", **kwargs)}
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(("func", "kwargs"), COMMUNITY_CALLS)
def test_only_the_communities_that_count_must_be_known(func, kwargs):
    G = nx.Graph([(0, 1), (0, 2), (1, 3), (2, 3), (1, 4), (3, 5)])
    nx.set_node_attributes(G, {0: "a", 1: "a", 3: "a", 4: "b"}, "community")
    H = ga.Graph.from_networkx(G, node_attrs="community")
    # The communities of 0 and 4 differ, so that of a common neighbor makes no difference
    pairs = [(0, 4), (1, 0), (4, 3)]
    result = [score for *_, score in func(H, pairs, **kwargs)]
    assert result == pytest.approx([score for *_, score in func(G, pairs, **kwargs)])
    for pair in [(0, 5), (5, 0), (0, 3)]:  # 2, a common neighbor of 0 and 3, has none
        for graph in (G, H):
            with pytest.raises(nx.NetworkXAlgorithmError):
                list(func(graph, [pair], **kwargs))


def test_within_inter_cluster_needs_a_positive_delta():
    with pytest.raises(nx.NetworkXAlgorithmError, match="greater than zero"):
        nx.within_inter_cluster(ga.Graph.from_networkx(nx.path_graph(3)), delta=0)


@pytest.mark.parametrize(("func", "kwargs"), COMMUNITY_CALLS)
def test_communities_where_ids_are_not_in_node_order(func, kwargs):
    G, pairs = _random_case(4)
    nx.set_node_attributes(G, {node: "abc"[node % 3] for node in G}, "community")
    H = ga.Graph(ga.Graph.from_networkx(G)._A, key_to_id={node: node for node in reversed(list(G))})
    nx.set_node_attributes(H, nx.get_node_attributes(G, "community"), "community")
    expected = [score for *_, score in func(G, pairs, **kwargs)]
    assert [score for *_, score in func(H, pairs, **kwargs)] == pytest.approx(expected)


@pytest.mark.parametrize(("func", "kwargs"), COMMUNITY_CALLS)
def test_networkx_answers_for_communities_that_are_not_hashable(func, kwargs):
    G = nx.complete_graph(4)
    nx.set_node_attributes(G, {node: [node % 2] for node in G}, "community")
    expected = list(func(G, [(0, 2)], **kwargs))
    with nx.config.backend_priority(algos=["graphblas"]):
        assert list(func(G, [(0, 2)], **kwargs)) == expected
    H = ga.Graph.from_networkx(G, node_attrs="community")
    with pytest.raises(NotImplementedError, match="must be hashable"):
        getattr(nxapi, func.__name__)(H, [(0, 2)], **kwargs)
