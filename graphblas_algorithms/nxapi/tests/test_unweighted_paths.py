"""The unweighted shortest-path names and `predecessor` against NetworkX.

A graph can have several shortest paths between two nodes, and NetworkX's choice follows the
order each node's edges were added, which a matrix does not keep. So these tests check that each
path is a shortest path in the graph, between the nodes NetworkX gives, with NetworkX's length,
and not which one it is; `predecessor`'s lists are compared as sets. Errors, cutoffs and when
`all_pairs_shortest_path` raises are NetworkX's exactly.
"""

import math
from collections.abc import Iterator
from itertools import pairwise

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import nxapi
from graphblas_algorithms.algorithms.shortest_paths import unweighted
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

CUTOFFS = [None, 0, 1, 2, 3, 1.5, 2.5, -1, -0.5, math.nan, math.inf, True, False, 100]


def ours(name, *args, **kwargs):
    return getattr(nx, name)(*args, **kwargs, backend="graphblas")


def theirs(name, *args, **kwargs):
    return getattr(nx, name)(*args, **kwargs, backend="networkx")


def outcome(name, *args, backend, **kwargs):
    """`("value", result)`, or `("raises", type, message)` for what the call raised."""
    try:
        return "value", getattr(nx, name)(*args, **kwargs, backend=backend)
    except Exception as exc:
        return "raises", type(exc), str(exc)


def assert_path(G, path, first, last, length):
    """`path` is a list of `length` edges of `G` from `first` to `last`."""
    assert type(path) is list
    assert len(path) == length + 1
    assert path[0] == first
    assert path[-1] == last
    for u, v in pairwise(path):
        assert G.has_edge(u, v), (path, u, v)


def assert_paths_from(G, got, want, source):
    """`got` maps NetworkX's nodes to a shortest path from `source`, of NetworkX's length."""
    assert type(got) is dict
    assert got.keys() == want.keys()
    for node, path in got.items():
        assert_path(G, path, source, node, len(want[node]) - 1)


def assert_paths_to(G, got, want, target):
    assert type(got) is dict
    assert got.keys() == want.keys()
    for node, path in got.items():
        assert_path(G, path, node, target, len(want[node]) - 1)


def assert_predecessors(got, want):
    """Each node's predecessors: NetworkX's, each once, in any order."""
    assert type(got) is dict
    assert got.keys() == want.keys()
    for node, preds in got.items():
        assert type(preds) is list
        assert len(preds) == len(set(preds))
        assert set(preds) == set(want[node]), node


def assert_levels(got, want):
    assert type(got) is dict
    assert got == want
    assert all(type(level) is int for level in got.values())


def random_graph(seed):
    """A random graph: directed or not, in pieces, with self-loops, isolated nodes and labels.

    The nodes are added in a shuffled order, so that node order is not the order of the labels.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 26))
    G = nx.DiGraph() if seed % 2 else nx.Graph()
    labels = [
        list(range(n)),
        [f"n{i}" for i in range(n)],
        [(i, "t") for i in range(n)],
        [i if i % 3 else f"s{i}" for i in range(n)],
    ][seed // 2 % 4]
    order = rng.permutation(n)
    G.add_nodes_from(labels[i] for i in order)
    p = float(rng.choice([0.03, 0.08, 0.15, 0.3]))
    loops = rng.random() < 0.5
    for i in range(n):
        for j in range(n):
            if (i != j or loops) and rng.random() < p:
                G.add_edge(labels[i], labels[j])
    nodes = list(G)
    sources = [nodes[int(i)] for i in rng.integers(0, n, size=min(n, 3))]
    cutoff = CUTOFFS[int(rng.integers(0, len(CUTOFFS)))]
    return G, sources, cutoff


SEEDS = range(320)


@pytest.mark.parametrize("seed", SEEDS)
def test_random_graphs(seed):
    G, sources, cutoff = random_graph(seed)
    for source in sources:
        for kw in [{}, {"cutoff": cutoff}]:
            want = theirs("single_source_shortest_path", G, source, **kw)
            assert_paths_from(G, ours("single_source_shortest_path", G, source, **kw), want, source)
            want = theirs("single_target_shortest_path", G, source, **kw)
            assert_paths_to(G, ours("single_target_shortest_path", G, source, **kw), want, source)
            pred, seen = theirs("predecessor", G, source, return_seen=True, **kw)
            got = ours("predecessor", G, source, return_seen=True, **kw)
            assert type(got) is tuple
            assert_predecessors(got[0], pred)
            assert_levels(got[1], seen)
            assert_predecessors(ours("predecessor", G, source, **kw), pred)
            for target in [*sources, *list(G)[:4]]:
                want = theirs("predecessor", G, source, target, return_seen=True, **kw)
                got = ours("predecessor", G, source, target, return_seen=True, **kw)
                assert type(got) is tuple
                assert_predecessors({target: got[0]}, {target: want[0]})
                assert type(got[1]) is int
                assert got[1] == want[1]
                got = ours("predecessor", G, source, target, **kw)
                assert_predecessors({target: got}, {target: want[0]})
        want = theirs("shortest_path", G, source=source)
        assert_paths_from(G, ours("shortest_path", G, source=source), want, source)
        want = theirs("shortest_path", G, target=source)
        assert_paths_to(G, ours("shortest_path", G, target=source), want, source)
        B = Dispatcher.convert_from_nx(G)  # a pair of a NetworkX graph is left to NetworkX
        for target in G:
            want = outcome("shortest_path", G, source, target, backend="networkx")
            got = outcome("shortest_path", B, source, target, backend=None)
            if want[0] == "raises":
                assert got == want  # NetworkXNoPath
            else:
                assert got[0] == "value"
                assert_path(G, got[1], source, target, len(want[1]) - 1)
    want = dict(theirs("all_pairs_shortest_path", G, cutoff=cutoff))
    got = ours("all_pairs_shortest_path", G, cutoff=cutoff)
    assert isinstance(got, Iterator)
    got = list(got)
    assert [node for node, _paths in got] == list(want)
    for source, paths in got:
        assert_paths_from(G, paths, want[source], source)
    want = dict(theirs("shortest_path", G))
    got = ours("shortest_path", G)
    assert isinstance(got, Iterator)
    got = list(got)
    assert [node for node, _paths in got] == list(want)
    for source, paths in got:
        assert_paths_from(G, paths, want[source], source)


def test_random_graphs_with_small_batches(monkeypatch):
    """`all_pairs_shortest_path` in batches of a few sources gives the same paths."""
    for seed in range(40):
        G, _, cutoff = random_graph(seed)
        want = dict(theirs("all_pairs_shortest_path", G, cutoff=cutoff))
        for entries in [1, 7, 30]:
            monkeypatch.setattr(unweighted, "_BATCH_ENTRIES", entries)
            got = list(ours("all_pairs_shortest_path", G, cutoff=cutoff))
            assert [node for node, _paths in got] == list(want)
            for source, paths in got:
                assert_paths_from(G, paths, want[source], source)


@pytest.mark.parametrize("fewest", [1, 2, 5])
def test_paths_built_in_arrays(monkeypatch, fewest):
    """Levels of `fewest` nodes or more are built in arrays, the others a path at a time."""
    monkeypatch.setattr(unweighted, "_ARRAY_LEVEL", fewest)
    for seed in range(0, 320, 3):
        G, sources, cutoff = random_graph(seed)
        for source in sources:
            want = theirs("single_source_shortest_path", G, source, cutoff=cutoff)
            got = ours("single_source_shortest_path", G, source, cutoff=cutoff)
            assert_paths_from(G, got, want, source)
            want = theirs("single_target_shortest_path", G, source, cutoff=cutoff)
            got = ours("single_target_shortest_path", G, source, cutoff=cutoff)
            assert_paths_to(G, got, want, source)
        want = dict(theirs("all_pairs_shortest_path", G, cutoff=cutoff))
        got = list(ours("all_pairs_shortest_path", G, cutoff=cutoff))
        assert [node for node, _paths in got] == list(want)
        for source, paths in got:
            assert_paths_from(G, paths, want[source], source)


def two_routes():
    """0 reaches 3 through 1 and through 2; 4 hangs off 3, and 5 is apart."""
    G = nx.Graph([(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)])
    G.add_node(5)
    return G


def two_routes_directed():
    G = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)])
    G.add_node(5)
    return G


# Each name's call with `node` where a node goes: (name, args after the graph, kwargs).
ABSENT = {
    "single_source_shortest_path": lambda node: ("single_source_shortest_path", (node,), {}),
    "single_target_shortest_path": lambda node: ("single_target_shortest_path", (node,), {}),
    "predecessor": lambda node: ("predecessor", (node,), {}),
    "predecessor with a target": lambda node: ("predecessor", (node, 0), {}),
    "predecessor of the node": lambda node: ("predecessor", (0, node), {"return_seen": True}),
    "shortest_path from": lambda node: ("shortest_path", (), {"source": node}),
    "shortest_path to": lambda node: ("shortest_path", (), {"target": node}),
    "shortest_path pair from": lambda node: ("shortest_path", (node, 0), {}),
    "shortest_path pair to": lambda node: ("shortest_path", (0, node), {}),
    "shortest_path pair from and to": lambda node: ("shortest_path", (node, "absent"), {}),
}


@pytest.mark.parametrize("case", sorted(ABSENT))
@pytest.mark.parametrize("node", [9, "absent", [1], None, (0,)], ids=repr)
@pytest.mark.parametrize("make", [two_routes, two_routes_directed])
def test_absent_nodes_as_networkx(case, node, make):
    """NetworkX's error and message, or its answer (`predecessor` of an absent target is [])."""
    G = make()
    name, args, kwargs = ABSENT[case](node)
    if node is None and name == "shortest_path" and "absent" not in args:
        return  # None is no node to shortest_path, but "every node" (tested above)
    want = outcome(name, G, *args, backend="networkx", **kwargs)
    if "pair" in case:
        # A pair of a NetworkX graph is left to NetworkX; the backend's own graph is served.
        got = outcome(name, Dispatcher.convert_from_nx(G), *args, backend=None, **kwargs)
    else:
        got = outcome(name, G, *args, backend="graphblas", **kwargs)
    if want[0] == "value" and want[1] != ([], -1):
        # The whole of `predecessor`'s answer, its lists in any order.
        assert got[0] == "value"
        assert_predecessors(got[1][0], want[1][0])
        assert_levels(got[1][1], want[1][1])
        return
    assert got == want


@pytest.mark.parametrize(
    "name", ["single_source_shortest_path", "single_target_shortest_path", "predecessor"]
)
@pytest.mark.parametrize("cutoff", [*CUTOFFS, "a", [], [1], 7.0, -math.inf])
@pytest.mark.parametrize("make", [two_routes, two_routes_directed])
def test_cutoffs_as_networkx_reads_them(name, cutoff, make):
    """Which levels a cutoff reaches, and the TypeError for one NetworkX cannot compare."""
    G = make()
    want = outcome(name, G, 0, cutoff=cutoff, backend="networkx")
    got = outcome(name, G, 0, cutoff=cutoff, backend="graphblas")
    if want[0] == "raises":
        assert got == want  # TypeError
        return
    assert got[0] == "value"
    got, want = got[1], want[1]
    if name == "predecessor":
        assert_predecessors(got, want)
    elif name == "single_source_shortest_path":
        assert_paths_from(G, got, want, 0)
    else:
        assert_paths_to(G, got, want, 0)


def test_an_absent_node_is_checked_before_the_cutoff():
    G = two_routes()
    for name in ["single_source_shortest_path", "single_target_shortest_path", "predecessor"]:
        with pytest.raises(nx.NodeNotFound):
            ours(name, G, 9, cutoff="a")


def test_predecessor_reads_the_cutoff_before_the_target():
    G = two_routes()
    with pytest.raises(TypeError, match="'<=' not supported"):
        ours("predecessor", G, 0, [1], cutoff="a")
    with pytest.raises(TypeError) as info:
        ours("predecessor", G, 0, [1])
    with pytest.raises(TypeError) as want:
        theirs("predecessor", G, 0, [1])
    assert str(info.value) == str(want.value)


@pytest.mark.parametrize("make", [two_routes, two_routes_directed])
def test_all_pairs_raises_when_networkx_does(make):
    """Nothing is read until the first pair is asked for, as in NetworkX's generator."""
    G = make()
    got = ours("all_pairs_shortest_path", G, cutoff="a")
    want = theirs("all_pairs_shortest_path", G, cutoff="a")
    assert isinstance(got, Iterator)
    with pytest.raises(TypeError) as exc:
        next(want)
    with pytest.raises(TypeError) as info:
        next(got)
    assert str(info.value) == str(exc.value)
    # A graph without nodes has no source to read the cutoff for.
    assert list(ours("all_pairs_shortest_path", nx.Graph(), cutoff="a")) == []
    assert list(ours("shortest_path", nx.Graph())) == []


def test_all_pairs_holds_one_batch(monkeypatch):
    """The walks are made a batch at a time, the next batch when its first node is asked for."""
    batches = []
    real = unweighted._batch_parent_levels

    def counted(G, sources, depth):
        batches.append(sources.tolist())
        return real(G, sources, depth)

    monkeypatch.setattr(unweighted, "_batch_parent_levels", counted)
    monkeypatch.setattr(unweighted, "_BATCH_ENTRIES", 12)
    G = nx.path_graph(6)
    got = ours("all_pairs_shortest_path", G)
    assert batches == []
    next(got)
    assert batches == [[0, 1]]
    next(got)
    assert batches == [[0, 1]]
    next(got)
    assert batches == [[0, 1], [2, 3]]


@pytest.mark.parametrize("name", ["single_source_shortest_path", "predecessor"])
def test_the_source_is_kept_as_given(name):
    """NetworkX's paths and keys hold the source object passed, such as 1.0 for node 1."""
    G = nx.path_graph(4)
    got = ours(name, G, 1.0)
    want = theirs(name, G, 1.0)
    assert {(key, type(key)) for key in got} == {(key, type(key)) for key in want}
    if name == "predecessor":
        assert {type(node) for preds in got.values() for node in preds} == {
            type(node) for preds in want.values() for node in preds
        }
    else:
        assert all(type(path[0]) is float for path in got.values())
    B = Dispatcher.convert_from_nx(G)
    assert type(nx.shortest_path(B, 1.0, 3)[0]) is float
    assert type(nx.shortest_path(B, 1, 3.0)[-1]) is float


@pytest.mark.parametrize("make", [two_routes, two_routes_directed])
def test_both_routes_count_as_predecessors(make):
    G = make()
    pred, seen = ours("predecessor", G, 0, return_seen=True)
    assert_predecessors(pred, {0: [], 1: [0], 2: [0], 3: [1, 2], 4: [3]})
    assert_levels(seen, {0: 0, 1: 1, 2: 1, 3: 2, 4: 3})
    assert sorted(ours("predecessor", G, 0, 3)) == [1, 2]
    assert ours("predecessor", G, 0, 3, return_seen=True)[1] == 2
    assert ours("predecessor", G, 0, 5, return_seen=True) == ([], -1)
    assert ours("predecessor", G, 0, 0, return_seen=True) == ([], 0)
    assert ours("predecessor", G, 0, 4, cutoff=2, return_seen=True) == ([], -1)
    assert ours("predecessor", G, 0, "absent", return_seen=True) == ([], -1)
    assert nx.shortest_path(Dispatcher.convert_from_nx(G), 0, 4) in ([0, 1, 3, 4], [0, 2, 3, 4])


def test_shortest_path_with_weight_is_left_to_networkx():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (0, 2, 5)])
    bound = {"G": G, "weight": "weight"}
    assert isinstance(Dispatcher.can_run("shortest_path", (G,), {"weight": "weight"}), str)
    assert nxapi.shortest_path._can_run(bound) is not None
    with pytest.raises(NotImplementedError, match="without `weight`"):
        nxapi.shortest_path(G, 0, weight="weight")
    with nx.config.backend_priority(algos=["graphblas"]), nx.config(fallback_to_nx=False):
        assert nx.shortest_path(G, 0, weight="weight")[2] == [0, 1, 2]
        assert nx.shortest_path(G, 0)[2] == [0, 2]
    assert Dispatcher.can_run("shortest_path", (G,), {}) is True


def test_a_pair_of_a_networkx_graph_is_left_to_networkx():
    """NetworkX's search from both ends costs less than a conversion; its answer is given."""
    G = two_routes()
    B = Dispatcher.convert_from_nx(G)
    assert isinstance(Dispatcher.can_run("shortest_path", (G, 0, 4), {}), str)
    assert isinstance(Dispatcher.can_run("shortest_path", (G,), {"source": 0, "target": 4}), str)
    assert Dispatcher.can_run("shortest_path", (B, 0, 4), {}) is True
    assert Dispatcher.can_run("shortest_path", (G, 0), {}) is True
    assert Dispatcher.can_run("shortest_path", (G,), {"target": 4}) is True
    with pytest.raises(NotImplementedError, match="between two nodes"):
        nxapi.shortest_path(G, 0, 4)
    with nx.config.backend_priority(algos=["graphblas"]), nx.config(fallback_to_nx=False):
        assert nx.shortest_path(G, 0, 4) == theirs("shortest_path", G, 0, 4)
    assert_path(G, nxapi.shortest_path(B, 0, 4), 0, 4, 3)


@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("method", ["unweighted", "bad", "dijkstra", "bellman-ford"])
@pytest.mark.parametrize("pair", [False, True])
def test_shortest_path_methods(method, weight, pair):
    """An unknown method raises NetworkX's ValueError; a weight is left to NetworkX."""
    G = two_routes()
    ends = (0, 4) if pair else (0,)
    kwargs = {"weight": weight, "method": method}
    want = outcome("shortest_path", G, *ends, backend="networkx", **kwargs)
    with nx.config.backend_priority(algos=["graphblas"]), nx.config(fallback_to_nx=False):
        got = outcome("shortest_path", G, *ends, backend=None, **kwargs)
    if want[0] == "raises":
        assert got == want
        if weight is None:
            B = Dispatcher.convert_from_nx(G)
            assert outcome("shortest_path", B, *ends, backend=None, **kwargs) == want
        return
    assert got[0] == "value"
    if pair:
        assert_path(G, got[1], 0, 4, len(want[1]) - 1)
    else:
        assert_paths_from(G, got[1], want[1], 0)


@pytest.mark.parametrize("make", [two_routes, two_routes_directed])
def test_no_path_between_a_pair(make):
    G = make()
    B = Dispatcher.convert_from_nx(G)
    want = outcome("shortest_path", G, 4, 5, backend="networkx")
    assert want[:2] == ("raises", nx.NetworkXNoPath)
    assert outcome("shortest_path", B, 4, 5, backend=None) == want
    assert nx.shortest_path(B, 5, 5) == [5]


def test_backend_graph_input():
    """A converted graph is served for every name, with nothing to fall back on."""
    G = two_routes_directed()
    B = Dispatcher.convert_from_nx(G)
    assert_paths_from(
        G, nx.single_source_shortest_path(B, 0), theirs("single_source_shortest_path", G, 0), 0
    )
    assert_paths_to(
        G, nx.single_target_shortest_path(B, 4), theirs("single_target_shortest_path", G, 4), 4
    )
    assert_predecessors(nx.predecessor(B, 0), theirs("predecessor", G, 0))
    assert_path(G, nx.shortest_path(B, 0, 4), 0, 4, 3)
    assert dict(nx.all_pairs_shortest_path(B)).keys() == set(G)


@pytest.mark.parametrize(
    "make",
    [
        lambda: nx.grid_2d_graph(6, 7),
        lambda: nx.gnm_random_graph(300, 900, seed=3),
        lambda: nx.gnm_random_graph(300, 700, seed=4, directed=True),
        lambda: nx.barbell_graph(5, 6),
    ],
)
def test_larger_graphs(make):
    G = make()
    B = Dispatcher.convert_from_nx(G)
    nodes = list(G)
    for source in nodes[::37]:
        want = theirs("single_source_shortest_path", G, source)
        assert_paths_from(G, ours("single_source_shortest_path", G, source), want, source)
        want = theirs("single_target_shortest_path", G, source)
        assert_paths_to(G, ours("single_target_shortest_path", G, source), want, source)
        assert_predecessors(ours("predecessor", G, source), theirs("predecessor", G, source))
        for target in nodes[::53]:
            want = outcome("shortest_path", G, source, target, backend="networkx")
            got = outcome("shortest_path", B, source, target, backend=None)
            if want[0] == "raises":
                assert got == want
            else:
                assert got[0] == "value"
                assert_path(G, got[1], source, target, len(want[1]) - 1)
