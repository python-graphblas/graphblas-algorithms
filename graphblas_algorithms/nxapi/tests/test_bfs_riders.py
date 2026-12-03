"""bfs_tree, bfs_predecessors and bfs_labeled_edges against NetworkX.

A breadth-first tree is not unique, and NetworkX's follows the order each node's edges were
added, which a matrix does not keep. This backend's is `bfs_edges`'s: each node's parent is its
neighbor on the level above first in node order. So these tests check NetworkX's nodes, depths,
edges and labels, that the tree is a breadth-first tree, and this backend's own order; and that
a graph of this backend's is never converted.
"""

import collections
import functools
import gc
import itertools
import math
import warnings
from contextlib import contextmanager

import networkx as nx
import numpy as np
import pytest
from graphblas import Matrix

import graphblas_algorithms as ga
from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings(
    "ignore:Note. conversions to backend graphs",
    "ignore:\\s*bfs_predecessors is deprecated:DeprecationWarning",
)

RIDERS = ["bfs_tree", "bfs_predecessors", "bfs_labeled_edges"]


def _random_graph(seed, directed):
    """A small random graph with self-loops, isolated nodes and nodes added out of order."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 16))
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(rng.permutation(n).tolist())
    p = rng.choice([0.05, 0.15, 0.3, 0.6])
    for u in range(n):
        for v in range(n):
            if (directed or u <= v) and rng.random() < (p if u != v else 0.1):
                G.add_edge(u, v)
    return G


GRAPHS = {
    f"{'directed' if d else 'undirected'} {seed}": (seed, d)
    for d in [False, True]
    for seed in range(40)
}


def graph(label):
    return _random_graph(*GRAPHS[label])


def depths(G, sources, *, reverse=False, depth_limit=None):
    """Each node's depth in a breadth-first walk from `sources`, theirs 0."""
    step = G.predecessors if reverse and G.is_directed() else G.neighbors
    depth = dict.fromkeys(sources, 0)
    queue = collections.deque(depth)
    while queue:
        v = queue.popleft()
        if depth_limit is not None and not depth[v] < depth_limit:  # NaN too, as NetworkX
            continue
        for w in step(v):
            if w not in depth:
                depth[w] = depth[v] + 1
                queue.append(w)
    return depth


def assert_tree(G, source, T, *, reverse=False, depth_limit=None, native=False):
    """`T` is a breadth-first tree of `G` from `source`, as this backend gives it.

    NetworkX's nodes, each but the source the child of one parent a level up, joined to it in
    the walk's direction; the nodes in `bfs_edges`'s order, and its edges. For a graph of this
    backend's (`native`), this backend's DiGraph; for a NetworkX graph, NetworkX's DiGraph,
    built as NetworkX builds it from those edges.
    """
    want = nx.bfs_tree(G, source, reverse=reverse, depth_limit=depth_limit, backend="networkx")
    edges = list(
        nx.bfs_edges(G, source, reverse=reverse, depth_limit=depth_limit, backend="graphblas")
    )
    if native:
        assert type(T) is ga.DiGraph
        H = T.to_networkx()
    else:
        assert type(T) is nx.DiGraph
        H = T
        built = nx.DiGraph()
        built.add_node(source)
        built.add_edges_from(edges)
        assert [(u, list(nbrs)) for u, nbrs in T.adj.items()] == [
            (u, list(nbrs)) for u, nbrs in built.adj.items()
        ]
        assert [(type(u), data) for u, data in T.nodes(data=True)] == [
            (type(u), data) for u, data in built.nodes(data=True)
        ]
        assert T.graph == {}
    assert set(H) == set(want)
    depth = depths(G, [source], reverse=reverse, depth_limit=depth_limit)
    assert H.in_degree(source) == 0
    for child in H:
        if child != source:
            assert H.in_degree(child) == 1
            (parent,) = H.predecessors(child)
            assert depth[child] == depth[parent] + 1
            assert (
                (child, parent) in G.edges
                if reverse and G.is_directed()
                else (parent, child) in G.edges
            )
    assert all(not data for *_, data in H.edges(data=True))
    assert list(H) == [source, *(child for _parent, child in edges)]
    assert sorted(H.edges) == sorted(edges)


@pytest.mark.parametrize("depth_limit", [None, 0, 1, 2])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("label", sorted(GRAPHS))
def test_bfs_tree_is_a_breadth_first_tree(label, reverse, depth_limit):
    """Of a NetworkX graph through NetworkX, and of this backend's graph."""
    G = graph(label)
    B = (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G)
    for source in list(G)[:3]:
        T = nx.bfs_tree(G, source, reverse=reverse, depth_limit=depth_limit, backend="graphblas")
        assert_tree(G, source, T, reverse=reverse, depth_limit=depth_limit)
        T = nx.bfs_tree(B, source, reverse=reverse, depth_limit=depth_limit)
        assert_tree(G, source, T, reverse=reverse, depth_limit=depth_limit, native=True)


@pytest.mark.parametrize("depth_limit", [None, 1, 2.5])
@pytest.mark.parametrize("label", sorted(GRAPHS))
def test_bfs_predecessors_are_the_tree_s_parents(label, depth_limit):
    G = graph(label)
    for source in list(G)[:3]:
        got = list(nx.bfs_predecessors(G, source, depth_limit=depth_limit, backend="graphblas"))
        edges = nx.bfs_edges(G, source, depth_limit=depth_limit, backend="graphblas")
        assert got == [(child, parent) for parent, child in edges]
        want = nx.bfs_predecessors(G, source, depth_limit=depth_limit, backend="networkx")
        assert {child for child, _parent in got} == {child for child, _parent in want}


def assert_discovered_in_order(starts, edges):
    """Replay the walk: an edge to a node not yet reached is a tree edge, and no other is.

    As NetworkX labels them: the sources are reached first, and every other node by its tree
    edge, the first edge into it the walk yields. The sources are walked in the order given.
    """
    reached = set(starts)
    for u, v, label in edges:
        assert u in reached
        if label == "tree":
            assert v not in reached, (u, v, label)
            reached.add(v)
        else:
            assert v in reached, (u, v, label)
    tails = list(dict.fromkeys(u for u, _v, _label in edges))
    given = set(starts)
    assert [u for u in tails if u in given] == [u for u in starts if u in tails]


def assert_labeled(G, sources, got):
    """`got` holds NetworkX's edges and labels, with a breadth-first tree of this backend's."""
    want = list(nx.bfs_labeled_edges(G, sources, backend="networkx"))
    starts = [sources] if sources in G else list(dict.fromkeys(sources))
    depth = depths(G, starts)
    if G.is_directed():
        assert collections.Counter((u, v) for u, v, _ in got) == collections.Counter(
            (u, v) for u, v, _ in want
        )
    else:
        assert collections.Counter(frozenset((u, v)) for u, v, _ in got) == collections.Counter(
            frozenset((u, v)) for u, v, _ in want
        )
    assert collections.Counter(label for *_, label in got) == collections.Counter(
        label for *_, label in want
    )
    parents = collections.Counter()
    for u, v, label in got:
        if label == "level":
            assert depth[u] == depth[v]
        elif label == "reverse":
            assert G.is_directed()
            assert depth[v] < depth[u]
        else:
            assert depth[v] == depth[u] + 1
        if label == "tree":
            parents[v] += 1
    assert set(parents) == set(depth) - set(starts)
    assert set(parents.values()) <= {1}
    # The walk's order: each node's edges together, from nodes in order of depth
    tails = [u for u, _edges in itertools.groupby(got, key=lambda edge: edge[0])]
    assert len(tails) == len(set(tails))
    assert [depth[u] for u in tails] == sorted(depth[u] for u in tails)
    assert_discovered_in_order(starts, got)


@pytest.mark.parametrize("label", sorted(GRAPHS))
def test_bfs_labeled_edges_as_networkx(label):
    G = graph(label)
    nodes = list(G)
    for sources in [nodes[0], nodes[:2], nodes[::-1][:3], [nodes[0], nodes[0]]]:
        got = list(nx.bfs_labeled_edges(G, sources, backend="graphblas"))
        assert_labeled(G, sources, got)


@pytest.mark.parametrize("directed", [False, True])
def test_bfs_labeled_edges_tree_is_bfs_edges_tree(directed):
    for seed in range(20):
        G = _random_graph(seed, directed)
        source = next(iter(G))
        tree = [
            (u, v)
            for u, v, label in nx.bfs_labeled_edges(G, source, backend="graphblas")
            if label == "tree"
        ]
        assert sorted(tree) == sorted(nx.bfs_edges(G, source, backend="graphblas"))


def test_the_labels_are_networkx_s_own_strings(conversions):
    """NetworkX's `girth` compares them by identity."""
    from networkx.algorithms.traversal import breadth_first_search as theirs

    G = nx.DiGraph([(0, 1), (0, 2), (1, 2), (2, 0), (2, 2), (1, 3), (2, 3)])
    labels = {label for *_, label in nx.bfs_labeled_edges(G, 0, backend="graphblas")}
    expected = {theirs.TREE_EDGE, theirs.LEVEL_EDGE, theirs.FORWARD_EDGE, theirs.REVERSE_EDGE}
    assert labels == expected
    assert all(any(label is constant for constant in expected) for label in labels)
    H = nx.cycle_graph(7)
    H.add_edge(0, 3)
    assert nx.girth(H, backend="networkx") == 4
    before = conversions[0]
    with _priority(bfs_labeled_edges=["graphblas"]), _served_anyway("bfs_labeled_edges"):
        assert nx.girth(H) == 4
    assert conversions[0] == before + 1  # served from one conversion, from each node


@contextmanager
def _served_anyway(name):
    """`name` served on the automatic path whatever its `should_run` says."""
    func = getattr(Dispatcher, name)
    hook = func._should_run
    func._should_run = lambda bound: None
    try:
        yield
    finally:
        func._should_run = hook


def test_sources_not_in_node_order_are_walked_in_the_order_given():
    """A node one step from several sources is the child of the first given.

    Not the first in node order: so its first edge is its tree edge.
    """
    G = nx.Graph()
    G.add_nodes_from([0, 1, 2])
    G.add_edges_from([(2, 0), (1, 0)])
    want = [(2, 0, "tree"), (1, 0, "forward")]
    assert list(nx.bfs_labeled_edges(G, [2, 1], backend="networkx")) == want
    assert list(nx.bfs_labeled_edges(G, [2, 1], backend="graphblas")) == want
    got, error = _until_it_raises(nx.bfs_labeled_edges(G, [2, 99, 1], backend="graphblas"))
    assert (got, error) == ([(2, 0, "tree")], (99,))


def test_the_documented_labels_written_out():
    # 0 reaches 1 and 2; 1 and 2 reach 3; 2 also reaches 1 and back to 0; 3 has a loop.
    G = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3), (2, 1), (2, 0), (3, 3)])
    assert list(nx.bfs_labeled_edges(G, 0, backend="graphblas")) == [
        (0, 1, "tree"),
        (0, 2, "tree"),
        (1, 3, "tree"),
        (2, 0, "reverse"),
        (2, 1, "level"),
        (2, 3, "forward"),
        (3, 3, "level"),
    ]
    H = nx.Graph([(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 3)])
    assert list(nx.bfs_labeled_edges(H, 0, backend="graphblas")) == [
        (0, 1, "tree"),
        (0, 2, "tree"),
        (1, 2, "level"),
        (1, 3, "tree"),
        (2, 3, "forward"),
        (3, 3, "level"),
    ]


@pytest.mark.parametrize("depth_limit", [-math.inf, math.nan, -1, -0.5, 0, 0.5])
@pytest.mark.parametrize("directed", [False, True])
def test_a_depth_limit_of_0_or_less_walks_no_level(directed, depth_limit):
    """NetworkX walks while `depth < depth_limit`, so -inf and NaN walk nothing too; 0.5, one."""
    G = _random_graph(5, directed)
    source = next(iter(G))
    for B, backend in [
        (G, "graphblas"),
        ((ga.DiGraph if directed else ga.Graph).from_networkx(G), None),
    ]:
        T = nx.bfs_tree(B, source, depth_limit=depth_limit, backend=backend)
        assert_tree(G, source, T, depth_limit=depth_limit, native=backend is None)
        assert (list(T) == [source]) == (depth_limit != 0.5)
        for name in ["bfs_edges", "bfs_successors", "bfs_predecessors"]:
            got = getattr(nx, name)(B, source, depth_limit=depth_limit, backend=backend)
            want = getattr(nx, name)(G, source, depth_limit=depth_limit, backend="networkx")
            if depth_limit == 0.5:
                # One level, the source's neighbors, whose order may differ
                as_edges = {
                    "bfs_edges": set,
                    "bfs_successors": lambda pairs: {(p, c) for p, cs in pairs for c in cs},
                    "bfs_predecessors": lambda pairs: {(p, c) for c, p in pairs},
                }[name]
                assert (
                    as_edges(got)
                    == as_edges(want)
                    == {(source, c) for c in G[source] if c != source}
                )
            else:
                assert (
                    list(got) == list(want) == ([(source, [])] if name == "bfs_successors" else [])
                )


def test_a_deep_walk():
    G = nx.path_graph(1500, create_using=nx.DiGraph)
    T = nx.bfs_tree(G, 0, backend="graphblas")
    assert list(T) == list(range(1500))
    assert list(nx.bfs_predecessors(G, 0, backend="graphblas")) == [(i + 1, i) for i in range(1499)]
    assert [label for *_, label in nx.bfs_labeled_edges(G, 0, backend="graphblas")] == [
        "tree"
    ] * 1499


def test_the_walk_goes_only_as_far_as_the_edges_asked_for(monkeypatch):
    """As NetworkX's generator does, which `girth` stops early."""
    from graphblas_algorithms.algorithms.traversal import breadth_first_search as kernel

    walked = []
    levels = kernel._parent_levels

    def counted(*args):
        for level in levels(*args):
            walked.append(len(level[0]))
            yield level

    monkeypatch.setattr(kernel, "_parent_levels", counted)
    G = nx.path_graph(1000)
    edges = nx.bfs_labeled_edges(G, 0, backend="graphblas")
    assert next(edges) == (0, 1, "tree")
    assert len(walked) == 1
    for count in range(2, 200):
        next(edges)
        # Each part is about twice the last, and labelled once the level after it is known
        assert len(walked) <= 2 * count + 1
    assert len(list(edges)) == 999 - 199
    assert len(walked) == 999


def test_nodes_that_are_tuples():
    G = nx.grid_2d_graph(4, 3)
    for sources in [(0, 0), [(0, 0), (3, 2)], [(1, 1), (0, 0), (3, 2)]]:
        got = list(nx.bfs_labeled_edges(G, sources, backend="graphblas"))
        assert_labeled(G, sources, got)
        assert all(isinstance(u, tuple) and isinstance(v, tuple) for u, v, _label in got)
    T = nx.bfs_tree(G, (1, 2), backend="graphblas")
    assert_tree(G, (1, 2), T)
    edges = nx.bfs_edges(G, (1, 2), backend="graphblas")
    want = [(child, parent) for parent, child in edges]
    assert list(nx.bfs_predecessors(G, (1, 2), backend="graphblas")) == want


def test_ids_out_of_node_order():
    """A graph of this backend's whose ids do not follow its node order."""
    A = Matrix.from_coo([0, 1, 2], [1, 2, 0], True, nrows=3, ncols=3)
    G = ga.DiGraph(A, key_to_id={"c": 2, "a": 0, "b": 1})
    T = nx.bfs_tree(G, "a")
    assert list(T._key_to_id) == ["a", "b", "c"]
    assert sorted(T.to_networkx().edges) == [("a", "b"), ("b", "c")]
    assert list(nx.bfs_predecessors(G, "a")) == [("b", "a"), ("c", "b")]
    assert list(nx.bfs_labeled_edges(G, "c")) == [
        ("c", "a", "tree"),
        ("a", "b", "tree"),
        ("b", "c", "reverse"),
    ]


def test_a_source_is_kept_as_given():
    """As NetworkX keeps it: 1.0 for the node 1, where the walk starts from it."""
    G = nx.Graph([(1, 2), (2, 3), (3, 1)])
    T = nx.bfs_tree(G, 1.0, backend="graphblas")
    assert [type(node) for node in T] == [float, int, int]
    T = nx.bfs_tree(ga.Graph.from_networkx(G), 1.0)
    assert [type(node) for node in T._key_to_id] == [float, int, int]
    got = list(nx.bfs_predecessors(G, 1.0, backend="graphblas"))
    want = list(nx.bfs_predecessors(G, 1.0, backend="networkx"))
    assert [(child, parent, type(parent)) for child, parent in got] == [
        (2, 1.0, float),
        (3, 1.0, float),
    ]
    assert [tuple(map(type, edge)) for edge in got] == [tuple(map(type, edge)) for edge in want]
    want = list(nx.bfs_labeled_edges(G, [1.0], backend="networkx"))
    got = list(nx.bfs_labeled_edges(G, [1.0], backend="graphblas"))
    assert [tuple(map(type, edge[:2])) for edge in got] == [
        tuple(map(type, edge[:2])) for edge in want
    ]


def _error(call):
    try:
        list(call())
    except Exception as exc:
        return type(exc), str(exc)
    return None


ERRORS = {
    "bfs_tree absent": lambda G, **kw: nx.bfs_tree(G, "absent", **kw),
    "bfs_tree None": lambda G, **kw: nx.bfs_tree(G, None, **kw),
    "bfs_tree unhashable": lambda G, **kw: nx.bfs_tree(G, [0], **kw),
    "bfs_predecessors absent": lambda G, **kw: nx.bfs_predecessors(G, "absent", **kw),
    "bfs_predecessors unhashable": lambda G, **kw: nx.bfs_predecessors(G, [0], **kw),
    "bfs_labeled_edges absent": lambda G, **kw: nx.bfs_labeled_edges(G, [0, "absent"], **kw),
    "bfs_labeled_edges not a node": lambda G, **kw: nx.bfs_labeled_edges(G, 7, **kw),
    "bfs_labeled_edges unhashable": lambda G, **kw: nx.bfs_labeled_edges(G, [[0]], **kw),
}


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
@pytest.mark.parametrize("case", sorted(ERRORS))
def test_errors_as_networkx(case, cls):
    G = cls([(0, 1), (1, 2)])
    want = _error(lambda: ERRORS[case](G, backend="networkx"))
    got = _error(lambda: ERRORS[case](G, backend="graphblas"))
    assert want is not None
    if case.endswith("unhashable"):
        # Python's message names the container it hashed for
        want, got = want[0], got[0]
    assert got == want


def _until_it_raises(edges):
    """The edges yielded before a KeyError, and its args."""
    got = []
    edges = iter(edges)
    while True:
        try:
            edge = next(edges)
        except KeyError as exc:
            return got, exc.args
        got.append(edge)


@pytest.mark.parametrize("directed", [False, True])
def test_an_absent_source_raises_after_the_edges_of_those_before_it(directed):
    """NetworkX walks the sources first, in order, and raises where it meets one not a node."""
    for seed in range(20):
        G = _random_graph(seed, directed)
        nodes = list(G)
        for sources in [[*nodes[:1], "absent", *nodes[1:3]], [*nodes[:3], "absent", "gone"]]:
            theirs, error = _until_it_raises(nx.bfs_labeled_edges(G, sources, backend="networkx"))
            ours, our_error = _until_it_raises(
                nx.bfs_labeled_edges(G, sources, backend="graphblas")
            )
            assert our_error == error == ("absent",)
            # The tree may differ, so which of these edges are tree edges and which forward
            assert sorted((u, v, label == "level") for u, v, label in ours) == sorted(
                (u, v, label == "level") for u, v, label in theirs
            )
            assert_discovered_in_order([node for node in sources if node in G], ours)


@pytest.mark.parametrize("name", ["bfs_predecessors", "bfs_labeled_edges"])
def test_errors_wait_for_the_first_edge(name):
    G = nx.path_graph(3)
    gen = getattr(nx, name)(G, "absent", backend="graphblas")
    with pytest.raises((nx.NetworkXError, TypeError, KeyError)):
        next(gen)


def test_no_sources_give_no_edges():
    G = nx.path_graph(3)
    assert list(nx.bfs_labeled_edges(G, [], backend="graphblas")) == []
    assert list(nx.bfs_labeled_edges(G, iter([2]), backend="graphblas")) == [
        (2, 1, "tree"),
        (1, 0, "tree"),
    ]


def test_bfs_predecessors_warns_as_networkx_does():
    G = nx.path_graph(3)
    with warnings.catch_warnings(record=True) as theirs:
        warnings.simplefilter("always")
        list(nx.bfs_predecessors(G, 0, backend="networkx"))
    with warnings.catch_warnings(record=True) as ours:
        warnings.simplefilter("always")
        gen = nx.bfs_predecessors(G, 0, backend="graphblas")
        assert not [w for w in ours if w.category is DeprecationWarning]  # not before the walk
        list(gen)
    theirs = [(w.category, str(w.message)) for w in theirs if w.category is DeprecationWarning]
    ours = [(w.category, str(w.message)) for w in ours if w.category is DeprecationWarning]
    assert ours == theirs


@pytest.mark.parametrize("name", ["bfs_tree", "bfs_predecessors"])
def test_sort_neighbors_is_declined(name):
    G = nx.path_graph(4)
    assert Dispatcher.can_run(name, (G, 0), {}) is True
    reason = Dispatcher.can_run(name, (G, 0), {"sort_neighbors": sorted})
    assert isinstance(reason, str)

    def call():
        rv = getattr(nxapi, name)(G, 0, sort_neighbors=sorted)
        return rv if name == "bfs_tree" else list(rv)

    with pytest.raises(NotImplementedError, match="sort_neighbors"):
        call()


@pytest.fixture
def conversions(monkeypatch):
    """The number of graphs converted from NetworkX since the test began."""
    count = [0]
    convert = Dispatcher.convert_from_nx

    def counting(*args, **kwargs):
        count[0] += 1
        return convert(*args, **kwargs)

    monkeypatch.setattr(Dispatcher, "convert_from_nx", staticmethod(counting))
    return count


@pytest.fixture
def served(monkeypatch):
    """The calls of each of these names this backend has served since the test began."""
    count = collections.Counter()
    for name in RIDERS:
        func = getattr(Dispatcher, name)

        @functools.wraps(func)  # keeps its `_can_run` and `_should_run`
        def counting(*args, _name=name, _func=func, **kwargs):
            count[_name] += 1
            return _func(*args, **kwargs)

        monkeypatch.setattr(Dispatcher, name, staticmethod(counting))
    return count


@pytest.mark.parametrize("directed", [False, True])
def test_a_graph_of_this_backend_s_is_never_converted(directed, conversions):
    G = _random_graph(3, directed)
    B = (ga.DiGraph if directed else ga.Graph).from_networkx(G)
    source = next(iter(G))
    T = nx.bfs_tree(B, source)
    predecessors = list(nx.bfs_predecessors(B, source))
    edges = list(nx.bfs_edges(B, source))
    labeled = list(nx.bfs_labeled_edges(B, source))
    # The tree is this backend's too, so a call on it stays here
    from_tree = list(nx.bfs_labeled_edges(T, source))
    assert conversions[0] == 0
    assert_tree(G, source, T, native=True)
    assert predecessors == [(child, parent) for parent, child in edges]
    assert_labeled(G, source, labeled)
    assert [label for *_, label in from_tree] == ["tree"] * (len(T) - 1)


@contextmanager
def _priority(**names):
    """NetworkX's priority for the names given (or `algos`), with fallback on, for the duration."""
    priority = nx.config.backend_priority
    saved = {key: list(priority[key]) for key in priority}
    try:
        for key, value in names.items():
            priority[key] = value
        yield
    finally:
        for key in list(priority):
            if key not in saved:
                del priority[key]
        for key, value in saved.items():
            priority[key] = value


CALLS = {
    "bfs_predecessors": lambda G: list(nx.bfs_predecessors(G, 0)),
    "bfs_labeled_edges": lambda G: list(nx.bfs_labeled_edges(G, 0)),
}


def test_a_networkx_graph_goes_to_networkx_unless_it_is_converted_anyway(conversions, served):
    """`bfs_predecessors`: served where the graph is converted either way, else left to NetworkX.

    Either way: its conversion is cached, or NetworkX's own walk would call `bfs_edges` here.
    Elsewhere NetworkX's walk costs less than converting the graph.
    """
    name = "bfs_predecessors"
    G = nx.gnm_random_graph(30, 60, seed=1)
    with _priority(**{name: ["graphblas"]}):
        assert isinstance(Dispatcher.should_run(name, (G, 0), {}), str)
        CALLS[name](G)
    assert (conversions[0], served[name]) == (0, 0)
    with _priority(**{name: ["graphblas"], "bfs_edges": ["graphblas"]}):
        assert Dispatcher.should_run(name, (G, 0), {}) is True
    # Another name's call converts the graph and caches the conversion
    list(nx.bfs_edges(G, 0, backend="graphblas"))
    assert conversions[0] == 1
    with _priority(**{name: ["graphblas"]}):
        assert Dispatcher.should_run(name, (G, 0), {}) is True
        CALLS[name](G)
        assert (conversions[0], served[name]) == (1, 1)
        nx.config.cache_converted_graphs = False
        try:
            assert isinstance(Dispatcher.should_run(name, (G, 0), {}), str)
        finally:
            nx.config.cache_converted_graphs = True


def test_labeled_edges_of_a_networkx_graph_are_left_to_networkx(conversions):
    """Even with a conversion cached: NetworkX's `girth` reads a few edges from every node."""
    G = nx.gnm_random_graph(30, 60, seed=1)
    with _priority(bfs_labeled_edges=["graphblas"], bfs_edges=["graphblas"]):
        assert isinstance(Dispatcher.should_run("bfs_labeled_edges", (G, 0), {}), str)
        CALLS["bfs_labeled_edges"](G)
        assert conversions[0] == 0
        list(nx.bfs_edges(G, 0))
        assert conversions[0] == 1
        assert isinstance(Dispatcher.should_run("bfs_labeled_edges", (G, 0), {}), str)
    served = list(nx.bfs_labeled_edges(G, 0, backend="graphblas"))
    assert conversions[0] == 1
    assert_labeled(G, 0, served)


def test_networkx_s_own_walk_converts_where_bfs_edges_is_served_here(conversions):
    """Why `bfs_predecessors` is served then: declining it would not spare the conversion."""
    G = nx.gnm_random_graph(30, 60, seed=1)
    with _priority(bfs_edges=["graphblas"]):
        CALLS["bfs_predecessors"](G)
    assert conversions[0] == 1


def test_a_tree_of_a_networkx_graph_is_left_to_networkx(conversions, served):
    """On the automatic path, even with `bfs_edges` served here or a conversion cached.

    NetworkX's own `bfs_tree` builds the same DiGraph from the `bfs_edges` its priority names,
    and building NetworkX's DiGraph costs here what it costs NetworkX, which is no gain against
    this backend's cost per level on a deep graph.
    """
    G = nx.gnm_random_graph(30, 60, seed=1)
    want = nx.bfs_tree(G, 0, backend="networkx")
    with _priority(bfs_tree=["graphblas"], generators=["graphblas"]):
        assert isinstance(Dispatcher.should_run("bfs_tree", (G, 0), {}), str)
        T = nx.bfs_tree(G, 0)
    assert (conversions[0], served["bfs_tree"]) == (0, 0)
    assert type(T) is nx.DiGraph
    assert sorted(T.edges) == sorted(want.edges)  # NetworkX's own walk and tree
    with _priority(bfs_tree=["graphblas"], bfs_edges=["graphblas"]):
        assert isinstance(Dispatcher.should_run("bfs_tree", (G, 0), {}), str)
        # NetworkX's own walks with the bfs_edges served here, which converts the graph once
        assert_tree(G, 0, nx.bfs_tree(G, 0))
        assert (conversions[0], served["bfs_tree"]) == (1, 0)
        # The conversion is cached now
        assert isinstance(Dispatcher.should_run("bfs_tree", (G, 0), {}), str)
        assert_tree(G, 0, nx.bfs_tree(G, 0))
        assert (conversions[0], served["bfs_tree"]) == (1, 0)
    # By name it is served, from the cached conversion
    assert_tree(G, 0, nx.bfs_tree(G, 0, backend="graphblas"))
    assert (conversions[0], served["bfs_tree"]) == (1, 1)


def test_an_explicit_backend_is_served_without_a_cached_conversion(conversions):
    G = nx.path_graph(5)
    assert_tree(G, 0, nx.bfs_tree(G, 0, backend="graphblas"))
    assert conversions[0] == 1


def test_a_networkx_caller_gets_networkx_s_digraph_on_every_path(conversions, served):
    """Explicitly, from the wrapper itself, and on the automatic path, from NetworkX."""
    G = nx.gnm_random_graph(30, 60, seed=1)
    T = nx.bfs_tree(G, 0, backend="graphblas")
    assert_tree(G, 0, T)
    assert T.number_of_edges() == len(T) - 1
    assert list(T.successors(0)) == [
        v for u, v in nx.bfs_edges(G, 0, backend="graphblas") if u == 0
    ]
    assert next(iter(nx.topological_sort(T))) == 0
    assert served["bfs_tree"] == 1
    G = nx.gnm_random_graph(30, 60, seed=2)  # no conversion cached
    with _priority(generators=["graphblas"], algos=["graphblas"]):
        # Left to NetworkX, whose own bfs_tree walks with the bfs_edges served here
        assert isinstance(Dispatcher.should_run("bfs_tree", (G, 0), {}), str)
        assert_tree(G, 0, nx.bfs_tree(G, 0))
    G = nx.gnm_random_graph(30, 60, seed=3)
    with _priority(algos=["graphblas"]):
        # bfs_tree is not asked for: `generators` gives its priority, not `algos`
        assert_tree(G, 0, nx.bfs_tree(G, 0))
    assert served["bfs_tree"] == 1
    # A NetworkX graph handed to the wrapper itself
    assert_tree(G, 0, nxapi.bfs_tree(G, 0))
    # This backend's own conversion of it, made outside NetworkX, is this backend's graph
    B = ga.Graph.from_networkx(G)
    assert_tree(G, 0, nxapi.bfs_tree(B, 0), native=True)


def test_a_conversion_records_its_networkx_graph():
    """Weakly: the conversion is NetworkX's to keep, in the graph's cache."""
    from graphblas_algorithms.classes._utils import source_of

    G = nx.path_graph(4)
    B = Dispatcher.convert_from_nx(G)
    assert source_of(B) is G
    assert source_of(ga.Graph.from_networkx(G)) is None
    del G
    gc.collect()  # in NetworkX 3.6.1 a reference cycle keeps the graph until collected
    assert source_of(B) is None


def _k_core(G):
    return len(nx.k_core(G, 2))


def _components(G):
    return sum(map(len, nx.connected_components(G)))


@pytest.mark.parametrize("other", [_k_core, _components], ids=["k_core", "components"])
@pytest.mark.parametrize("other_first", [True, False])
def test_the_node_keys_are_cached_as_the_components_and_core_names_cache_them(other, other_first):
    """One cache entry, read by edge_bfs, these names, and the components and core names."""
    nxG = nx.gnm_random_graph(30, 60, seed=1)
    G = ga.Graph.from_networkx(nxG)
    if other_first:
        expected = other(nxG)
        assert other(G) == expected
    assert len(list(nx.edge_bfs(G, 0))) == 60
    assert len(list(nx.bfs_labeled_edges(G, 0))) == 60
    assert len(nx.bfs_tree(G, 0)) == len(list(nx.bfs_predecessors(G, 0))) + 1
    assert other(G) == other(nxG)


def test_a_cached_value_that_is_not_a_graph_of_this_backend_s_is_no_conversion():
    """NetworkX marks a conversion that failed, and anything may be put there by hand."""
    G = nx.path_graph(5)
    G.__networkx_cache__.setdefault("backends", {}).setdefault("graphblas", {})[
        (False, False)
    ] = object()
    for name in RIDERS:
        assert isinstance(Dispatcher.should_run(name, (G, 0), {}), str)


def test_the_tree_s_difference_is_in_networkx_s_docs():
    from _nx_graphblas import get_info

    for name in RIDERS:
        assert get_info()["functions"][name].get("additional_docs")
