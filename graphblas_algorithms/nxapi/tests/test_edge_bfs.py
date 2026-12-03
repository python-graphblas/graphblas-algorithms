"""edge_bfs against NetworkX: its edges once each, in a breadth-first order of the backend's.

The orientation is NetworkX's wherever the walk fixes it. NetworkX's order follows the order
each node's edges were added, which a matrix does not keep. So the edges are compared as a
multiset, and the order is checked to be breadth-first: each edge is met from a node no deeper
than its other end, the nodes edges are met from come in order of depth, and each node's edges
come together.
"""

import collections
import itertools

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

ORIENTATIONS = [None, "original", "reverse", "ignore"]


def _outcome(call):
    try:
        return "answer", call()
    except Exception as exc:
        return type(exc), str(exc)


def _three_ways(G, source=None, orientation=None, *, fresh=None):
    """NetworkX's outcome, graphblas's by name, and NetworkX's with graphblas first.

    `fresh`, if given, makes the source anew for each call (a generator is read once).
    """

    def call(**kw):
        src = fresh() if fresh is not None else source
        return list(nx.edge_bfs(G, src, orientation, **kw))

    want = _outcome(lambda: call(backend="networkx"))
    got = _outcome(lambda: call(backend="graphblas"))
    config = nx.config.backend_priority
    before, fallback = list(config.algos), nx.config.fallback_to_nx
    config.algos, nx.config.fallback_to_nx = ["graphblas"], False
    try:
        first = _outcome(call)
    finally:
        config.algos, nx.config.fallback_to_nx = before, fallback
    return want, got, first


def _sources(G, source):
    """The nodes NetworkX starts from, each once, in order."""
    if source is None:
        return list(G)
    if source in G:
        return [source]
    return list(dict.fromkeys(v for v in source if v in G))


def _depths(G, starts, orientation):
    """Each node's depth in the walk edge_bfs makes, its sources' 0."""
    if G.is_directed() and orientation == "reverse":
        step = G.predecessors
    elif G.is_directed() and orientation == "ignore":
        step = lambda v: itertools.chain(G.successors(v), G.predecessors(v))  # noqa: E731
    else:
        step = G.neighbors
    depth = dict.fromkeys(starts, 0)
    queue = collections.deque(starts)
    while queue:
        v = queue.popleft()
        for w in step(v):
            if w not in depth:
                depth[w] = depth[v] + 1
                queue.append(w)
    return depth


def _assert_edge_bfs(G, got, want, source, orientation):
    directed = G.is_directed()
    labeled = orientation is not None
    assert len(got) == len(want)
    assert all(len(e) == (3 if labeled else 2) for e in got)
    if directed and orientation == "ignore":
        # Between two nodes at one depth, which end meets the edge first is the walk's own.
        assert collections.Counter(e[:2] for e in got) == collections.Counter(e[:2] for e in want)
    elif directed:
        assert collections.Counter(got) == collections.Counter(want)
    else:

        def norm(edges):
            return collections.Counter((frozenset(e[:2]), e[2:]) for e in edges)

        assert norm(got) == norm(want)
    depth = _depths(G, _sources(G, source), orientation)
    met = []  # the node each edge is met from
    for edge in got:
        u, v = edge[:2]
        x, y = (v, u) if labeled and edge[2] == "reverse" else (u, v)
        if not directed or orientation == "ignore":
            assert depth[x] <= depth[y]
        met.append(x)
    assert [depth[x] for x in met] == sorted(depth[x] for x in met)
    blocks = [x for x, _ in itertools.groupby(met)]
    assert len(blocks) == len(set(blocks))  # each node's edges together


def _assert_this_backend_s_order(G, got, source, orientation):
    """The order the notes give: the sources as given, then each level in node order."""
    labeled = orientation is not None
    starts = _sources(G, source)
    depth = _depths(G, starts, orientation)
    index = {v: i for i, v in enumerate(G)}
    rank = {v: i for i, v in enumerate(starts)}
    met = [e[1] if labeled and e[2] == "reverse" else e[0] for e in got]
    met = [x for x, _ in itertools.groupby(met)]
    keys = [(depth[x], rank[x] if x in rank else index[x]) for x in met]
    assert keys == sorted(keys)


def _pick(rng, values):
    return values[int(rng.integers(len(values)))]


def _graph(rng, i):
    directed = i % 2 == 1
    n = _pick(rng, [0, 1, 2, 3, 5, 8, 13, 21, 40, 70])
    p = _pick(rng, [0.02, 0.06, 0.15, 0.4])
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(rng.permutation(n).tolist())  # node order is not label order
    pairs = [(int(a), int(b)) for a in range(n) for b in range(n) if a != b and rng.random() < p]
    G.add_edges_from(pairs[k] for k in rng.permutation(len(pairs)))  # nor is edge order
    if n and i % 4 == 0:
        G.add_edges_from((v, v) for v in rng.choice(n, 1 + n // 10, replace=False).tolist())
    if i % 7 == 0:
        G.add_nodes_from([n, n + 1])  # isolated
    if i % 5 == 0:
        G = nx.relabel_nodes(G, {v: f"v{v}" for v in G})
    return G


def _random_source(rng, G, i):
    nodes = list(G)
    kind = i % 5
    if kind == 0 or not nodes:
        return None
    if kind == 1:
        return _pick(rng, nodes)
    if kind == 2:
        picked = [_pick(rng, nodes) for _ in range(int(rng.integers(1, 4)))]
        return [*picked, "absent", picked[0]]  # an absent node is skipped, a repeat ignored
    if kind == 3:
        return [_pick(rng, nodes)]
    return []


GRAPHS = [_graph(np.random.default_rng(i), i) for i in range(320)]
CASES = [(i, orientation) for i in range(len(GRAPHS)) for orientation in ORIENTATIONS]


def test_there_are_enough_graphs():
    assert len(GRAPHS) >= 300


@pytest.mark.parametrize(("i", "orientation"), CASES)
def test_the_edges_of_a_breadth_first_walk(i, orientation):
    G = GRAPHS[i]
    source = _random_source(np.random.default_rng(1000 + i), G, i)
    want = list(nx.edge_bfs(G, source, orientation, backend="networkx"))
    got = list(nx.edge_bfs(G, source, orientation, backend="graphblas"))
    _assert_edge_bfs(G, got, want, source, orientation)
    _assert_this_backend_s_order(G, got, source, orientation)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_a_generator_of_sources(orientation):
    G = GRAPHS[3]
    nodes = list(G)[:3]
    want, got, first = _three_ways(G, orientation=orientation, fresh=lambda: (v for v in nodes))
    assert want[0] == got[0] == first[0] == "answer"
    _assert_edge_bfs(G, got[1], want[1], nodes, orientation)
    _assert_edge_bfs(G, first[1], want[1], nodes, orientation)


def test_a_string_is_read_by_its_characters():
    G = nx.DiGraph([("a", "b"), ("b", "c"), ("x", "a")])
    for source in ["ab", "bx", "zz"]:
        want, got, first = _three_ways(G, source)
        assert collections.Counter(got[1]) == collections.Counter(want[1])
        assert first == got


def test_a_node_that_is_a_string_is_one_node():
    G = nx.DiGraph([("ab", "c"), ("a", "b"), ("b", "d")])
    want, got, first = _three_ways(G, "ab")
    assert got == want == first == ("answer", [("ab", "c")])


ERRORS = {
    "absent node": (nx.Graph([(0, 1)]), 5, None),
    "absent node, directed": (nx.DiGraph([(0, 1)]), 5.5, None),
    "unhashable member": (nx.Graph([(0, 1)]), [0, [1]], None),
    "invalid orientation": (nx.DiGraph([(0, 1)]), 0, "hello"),
    "invalid orientation, every node": (nx.DiGraph([(0, 1)]), None, "both"),
    "unhashable orientation": (nx.DiGraph([(0, 1)]), [0], ["reverse"]),
}


@pytest.mark.parametrize("name", sorted(ERRORS))
def test_errors_as_networkx_s(name):
    G, source, orientation = ERRORS[name]
    want, got, first = _three_ways(G, source, orientation)
    assert want[0] is nx.NetworkXError
    assert got == want == first


NOT_ERRORS = {
    # NetworkX looks at `orientation` only after `source` names a node of a directed graph.
    "invalid orientation, no node": (nx.DiGraph([(0, 1)]), [7], "hello"),
    "invalid orientation, empty graph": (nx.DiGraph(), None, "hello"),
    # An undirected graph's edges are all "forward", whatever the orientation.
    "invalid orientation, undirected": (nx.Graph([(0, 1), (1, 2)]), 0, "hello"),
    "reverse, undirected": (nx.Graph([(0, 1), (1, 2)]), 1, "reverse"),
    "ignore, undirected": (nx.Graph([(0, 1), (1, 1)]), 0, "ignore"),
    "empty graph": (nx.Graph(), None, None),
    "empty source": (nx.Graph([(0, 1)]), [], "original"),
}


@pytest.mark.parametrize("name", sorted(NOT_ERRORS))
def test_what_networkx_answers(name):
    G, source, orientation = NOT_ERRORS[name]
    want, got, first = _three_ways(G, source, orientation)
    assert want[0] == "answer"
    assert got == want == first


def test_errors_come_when_the_first_edge_is_asked_for():
    G = nx.DiGraph([(0, 1)])
    for source, orientation in [(5, None), (0, "hello"), ([0, [1]], None)]:
        edges = nx.edge_bfs(G, source, orientation, backend="graphblas")
        with pytest.raises(nx.NetworkXError):
            next(edges)


def test_a_multigraph_is_left_to_networkx():
    G = nx.MultiDiGraph([(0, 1), (0, 1), (1, 0)])
    want, got, first = _three_ways(G, 0, "ignore")
    assert got[0] is NotImplementedError
    assert first == want


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_every_node_in_node_order(orientation):
    """With no source every node starts, in node order, so each node's edges come in turn."""
    G = nx.DiGraph()
    G.add_nodes_from([3, 1, 2, 0])
    G.add_edges_from([(0, 1), (1, 2), (2, 0), (3, 3), (2, 3)])
    got = list(nx.edge_bfs(G, None, orientation, backend="graphblas"))
    want = list(nx.edge_bfs(G, None, orientation, backend="networkx"))
    _assert_edge_bfs(G, got, want, None, orientation)
    met = [e[1] if orientation == "reverse" or e[2:] == ("reverse",) else e[0] for e in got]
    assert [x for x, _ in itertools.groupby(met)] == [v for v in G if v in met]


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_both_ways_between_two_nodes(orientation):
    G = nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 2)])
    want, got, first = _three_ways(G, 0, orientation)
    _assert_edge_bfs(G, got[1], want[1], 0, orientation)
    assert first == got


def test_a_backend_graph():
    G = nx.DiGraph([(0, 1), (1, 2), (3, 1)])
    H = ga.DiGraph.from_networkx(G)
    for orientation in ORIENTATIONS:
        for source in [None, 1, [3, 0]]:
            got = list(nxapi.edge_bfs(H, source, orientation))
            want = list(nx.edge_bfs(G, source, orientation, backend="networkx"))
            _assert_edge_bfs(G, got, want, source, orientation)


def test_a_backend_graph_whose_ids_are_not_in_node_order():
    A = Matrix.from_coo([0, 0, 2], [1, 2, 2], True, nrows=3, ncols=3)
    H = ga.DiGraph(A, key_to_id={"b": 1, "c": 2, "a": 0})  # a -> b, a -> c, c -> c
    G = nx.DiGraph([("a", "b"), ("a", "c"), ("c", "c")])
    for orientation in ORIENTATIONS:
        for source in [None, "a", ["c", "b"]]:
            got = list(nxapi.edge_bfs(H, source, orientation))
            want = list(nx.edge_bfs(G, source, orientation, backend="networkx"))
            _assert_edge_bfs(G, got, want, source, orientation)


def test_a_deep_walk():
    G = nx.path_graph(3000, create_using=nx.DiGraph)
    G.add_edge(2999, 0)
    for orientation in ORIENTATIONS:
        want = list(nx.edge_bfs(G, 1500, orientation, backend="networkx"))
        got = list(nx.edge_bfs(G, 1500, orientation, backend="graphblas"))
        _assert_edge_bfs(G, got, want, 1500, orientation)
        if orientation != "ignore":
            assert got == want  # one way to walk a cycle
