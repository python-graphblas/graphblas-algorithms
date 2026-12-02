import itertools
import types

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

# Each name with the arguments after `ebunch` it is called with; `alpha` takes both of
# common_neighbor_centrality's branches, and in the second the int, float and bool forms.
CALLS = {
    "jaccard_coefficient": {},
    "resource_allocation_index": {},
    "adamic_adar_index": {},
    "preferential_attachment": {},
    "common_neighbor_centrality": {},
    "common_neighbor_centrality, alpha=1": {"alpha": 1},
    "common_neighbor_centrality, alpha=1.0": {"alpha": 1.0},
    "common_neighbor_centrality, alpha=True": {"alpha": True},
    "common_neighbor_centrality, alpha=0": {"alpha": 0},
    "common_neighbor_centrality, alpha=0.5": {"alpha": 0.5},
    "common_neighbor_centrality, alpha=2": {"alpha": 2},
    "common_neighbor_centrality, alpha=-1.5": {"alpha": -1.5},
}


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


def _func(call):
    return getattr(nx, call.split(",")[0])


def _run(call, G, ebunch, **kwargs):
    """What a caller sees: the triples with each score's type, and an exception, with where."""
    func = _func(call)
    try:
        triples = func(G, ebunch, **CALLS[call], **kwargs)
    except Exception as exc:
        return "on the call", type(exc), str(exc)
    assert isinstance(triples, types.GeneratorType)
    seen = []
    try:
        for u, v, p in triples:
            seen.append((u, v, type(p), p))
    except Exception as exc:
        return seen, type(exc), str(exc)
    return seen


def _by_pair(G, seen):
    """The triples of `ebunch=None`, keyed by pair, each checked against NetworkX's for the pair.

    With `ebunch=None` the pairs come in the backend's order and orientation, where NetworkX's
    follow its sets; so each pair is checked to be a non-edge, once, scored as NetworkX scores it.
    """
    by_pair = {}
    for u, v, kind, p in seen:
        pair = frozenset((u, v))
        assert len(pair) == 2, "a self-pair"
        assert not G.has_edge(u, v), "an edge"
        assert pair not in by_pair, "a pair twice"
        by_pair[pair] = (kind, p)
    return by_pair


def _assert_same(call, G, ebunch):
    """The backend's triples are NetworkX's: in its order for an `ebunch`, by pair for None.

    Every non-edge can be scored (a common neighbor of two other nodes has degree 2 or more,
    and no pair is a self-pair), so with None neither side stops at an error.
    """
    expected = _run(call, G, ebunch)
    got = _run(call, G, ebunch, backend="graphblas")
    if ebunch is not None:
        assert got == _approx(expected)
        return
    assert isinstance(expected, list)
    assert isinstance(got, list)
    assert len(got) == len(expected)
    assert _by_pair(G, got) == _approx(_by_pair(G, expected))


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
    """Triples, each score's int or float type, and where an error stops them.

    A caller's pairs come in the caller's order; every non-edge in the backend's (`_by_pair`).
    """
    G = GRAPHS[graph]
    _assert_same(call, G, _ebunches(G)[which])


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
    """Sums over common neighbors may differ from NetworkX's in the last bits."""
    G, pairs = _random_case(seed)
    for ebunch in (pairs, None):
        _assert_same(call, G, ebunch)


@pytest.mark.parametrize("labels", ["str", "tuple", "shuffled"])
def test_every_non_edge_once_whatever_the_keys(labels):
    """Keys that are strings, tuples, or integers added out of order, each pair scored once."""
    G = nx.gnp_random_graph(40, 0.1, seed=3)
    order = np.random.default_rng(3).permutation(40).tolist()
    mapping = {
        "str": {i: f"n{j}" for i, j in enumerate(order)},
        "tuple": {i: (j % 3, str(j)) for i, j in enumerate(order)},
        "shuffled": {i: 1000 + 7 * j for i, j in enumerate(order)},
    }[labels]
    H = nx.Graph()
    H.add_nodes_from(mapping[i] for i in order)
    H.add_edges_from(nx.relabel_nodes(G, mapping).edges)
    _assert_same("jaccard_coefficient", H, None)
    assert len(list(nx.jaccard_coefficient(H, backend="graphblas"))) == len(list(nx.non_edges(H)))


@pytest.mark.parametrize("call", CALLS)
def test_the_null_graph(call):
    G = nx.Graph()
    for ebunch in (None, [], [(0, 1)]):
        _assert_same(call, G, ebunch)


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


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("which", _INVALID)
def test_ebunch_is_checked_on_the_call_as_networkx_checks_it(call, which):
    G = nx.path_graph(4)
    ebunch = _INVALID[which]
    expected = _run(call, G, ebunch)
    assert expected[0] == "on the call"
    assert _run(call, G, ebunch, backend="graphblas") == _approx(expected)


_CONTAINERS = {
    "tuple": lambda: ((0, 2), (1, 3)),
    "set": lambda: {(0, 2), (1, 3), (2, 0)},
    "lists for pairs": lambda: [[0, 2], [1, 3]],
    "dict items": {0: 2, 1: 3}.items,
    "range-like pairs": lambda: [range(2), range(1, 3)],
    "an iterator": lambda: iter([(0, 2), (1, 3)]),
    "a generator": lambda: ((u, v) for u, v in [(0, 2), (1, 3)]),
    "an iterator with an absent node": lambda: iter([(0, 2), (1, 7)]),
}


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("which", _CONTAINERS)
def test_ebunch_containers(call, which):
    """NetworkX reads `ebunch` twice, so an iterator is used up by the check and scores nothing."""
    G = nx.path_graph(4)
    expected = _run(call, G, _CONTAINERS[which]())
    assert _run(call, G, _CONTAINERS[which](), backend="graphblas") == _approx(expected)


def test_caller_pair_objects_are_yielded():
    G = nx.Graph([(1, 2), (2, 3)])
    u, v = 1.0, True  # equal to nodes 1 and 1
    [(a, b, p)] = nx.jaccard_coefficient(G, [(u, v)], backend="graphblas")
    assert a is u
    assert b is v
    assert p == next(nx.jaccard_coefficient(G, [(u, v)]))[2]


@pytest.mark.parametrize(
    ("call", "ebunch", "error"),
    [
        ("adamic_adar_index", [(0, 2), (1, 1), (1, 3)], ZeroDivisionError),
        ("common_neighbor_centrality", [(0, 2), (1, 1), (1, 3)], nx.NetworkXAlgorithmError),
        ("common_neighbor_centrality, alpha=1", [(0, 2), (2, 2)], nx.NetworkXAlgorithmError),
    ],
)
def test_a_pair_that_cannot_be_scored_raises_when_reached(call, ebunch, error):
    G = nx.path_graph(4)
    triples = _func(call)(G, ebunch, **CALLS[call], backend="graphblas")
    assert next(triples)[:2] == (0, 2)
    with pytest.raises(error):
        next(triples)


def test_self_loop_edges_do_not_raise_on_every_non_edge():
    G = nx.Graph([(0, 0), (0, 1), (1, 2)])
    G.add_node(3)
    _assert_same("common_neighbor_centrality", G, None)


def test_alpha_equal_to_one_takes_the_count_branch():
    G = nx.path_graph(5)
    for alpha in (1, 1.0, True, np.float64(1)):
        result = list(nxapi.common_neighbor_centrality(ga.Graph.from_networkx(G), [(0, 2)], alpha))
        assert result == [(0, 2, 1)]
        assert type(result[0][2]) is int


def test_other_alpha_types_are_left_to_networkx():
    from graphblas_algorithms.interface import Dispatcher

    G = nx.path_graph(5)
    name = "common_neighbor_centrality"
    for alpha in (np.float32(0.5), np.float64(0.5)):
        assert "networkx serves it" in Dispatcher.can_run(name, (G, [(0, 2)], alpha), {})
        assert "networkx serves it" in Dispatcher.can_run(name, (G,), {"alpha": alpha})
        with pytest.raises(NotImplementedError, match="networkx serves it"):
            nxapi.common_neighbor_centrality(ga.Graph.from_networkx(G), [(0, 2)], alpha)
    for alpha in (0.5, 2, False, np.float64(1)):
        assert Dispatcher.can_run(name, (G,), {"alpha": alpha}) is True


def test_ccpa_divides_as_networkx_does():
    """The score is ((1 - alpha) * n) / d, which is 1 here up to the last bit."""
    G = nx.path_graph(5)
    expected = list(nx.common_neighbor_centrality(G, [(0, 1)]))
    got = list(nx.common_neighbor_centrality(G, [(0, 1)], backend="graphblas"))
    assert [(u, v) for u, v, _ in got] == [(0, 1)]
    assert got[0][2] == pytest.approx(1.0, rel=1e-12)
    assert got[0][2] == pytest.approx(expected[0][2], rel=1e-12)


def test_ccpa_reads_distances_from_the_end_with_fewer_nodes():
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (5, 6)])
    fans = [(u, 4) for u in range(7)] + [(6, 0), (2, 6)]
    for ebunch in (fans, [(v, u) for u, v in fans]):
        expected = _run("common_neighbor_centrality", G, ebunch)
        assert _run("common_neighbor_centrality", G, ebunch, backend="graphblas") == _approx(
            expected
        )


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("cls", [nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph])
def test_directed_and_multigraphs_are_refused(call, cls):
    G = cls([(0, 1), (1, 2)])
    expected = _run(call, G, [(0, 2)])
    assert expected[:2] == ("on the call", nx.NetworkXNotImplemented)
    assert _run(call, G, [(0, 2)], backend="graphblas") == _approx(expected)
    with pytest.raises(nx.NetworkXNotImplemented):
        getattr(nxapi, call.split(",")[0])(G, [(0, 2)], **CALLS[call])


@pytest.mark.parametrize("call", CALLS)
def test_a_weighted_conversion_in_the_cache_is_read_for_its_structure(call):
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 5), (1, 2, 0.5), (0, 2, 3), (2, 3, 2), (3, 3, 4)])
    expected = _run(call, G, [(0, 3), (1, 3), (0, 1)])
    with nx.config(cache_converted_graphs=True):
        nx.pagerank(G, backend="graphblas")  # converts and caches with the weights
        assert _run(call, G, [(0, 3), (1, 3), (0, 1)], backend="graphblas") == _approx(expected)


@pytest.mark.parametrize(
    "name", ["cn_soundarajan_hopcroft", "ra_index_soundarajan_hopcroft", "within_inter_cluster"]
)
def test_the_community_attribute_names_are_left_to_networkx(name):
    """They read a node attribute, which a backend graph does not hold."""
    from _nx_graphblas import get_info

    assert name not in get_info()["functions"]
    assert not hasattr(ga.interface.Dispatcher, name)
    G = nx.path_graph(4)
    nx.set_node_attributes(G, {0: 0, 1: 0, 2: 1, 3: 1}, "community")
    with pytest.raises(NotImplementedError, match="not implemented by 'graphblas'"):
        getattr(nx, name)(G, [(0, 2)], backend="graphblas")
