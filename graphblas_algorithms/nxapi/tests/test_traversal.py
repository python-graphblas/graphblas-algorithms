"""The bfs names against NetworkX.

A graph can have several breadth-first trees, and a layer has no one order. NetworkX's tree and
order follow the order each node's edges were added, which a matrix does not keep. So the tests
check that a tree is a breadth-first tree at NetworkX's depths, and that the layers are
NetworkX's as sets; the exact sequence is checked only for this backend's own documented rule.
"""

import math

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms import nxapi
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")

CALLS = {
    "bfs_edges": lambda G, **kw: list(nx.bfs_edges(G, "absent", **kw)),
    "bfs_layers": lambda G, **kw: list(nx.bfs_layers(G, [0, "absent"], **kw)),
    "bfs_successors": lambda G, **kw: list(nx.bfs_successors(G, "absent", **kw)),
    "descendants_at_distance": lambda G, **kw: nx.descendants_at_distance(G, "absent", 1, **kw),
}


@pytest.mark.parametrize("name", sorted(CALLS))
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_an_absent_source_raises_networkx_s_error(name, cls):
    G = cls([(0, 1), (1, 2)])
    with pytest.raises(nx.NetworkXError) as theirs_:
        CALLS[name](G)
    with pytest.raises(nx.NetworkXError) as ours_:
        CALLS[name](G, backend="graphblas")
    assert str(ours_.value) == str(theirs_.value)


def ours(name, G, *args, **kwargs):
    return list(getattr(nx, name)(G, *args, **kwargs, backend="graphblas"))


def theirs(name, G, *args, **kwargs):
    return list(getattr(nx, name)(G, *args, **kwargs, backend="networkx"))


def assert_breadth_first_tree(G, source, edges, *, reverse=False, depth_limit=None):
    """Each node reached once, at NetworkX's depth, under an edge from the level above.

    The edges come level by level, as a breadth-first walk yields them.
    """
    H = G.reverse(copy=False) if reverse and G.is_directed() else G
    depth = {}
    for d, layer in enumerate(theirs("bfs_layers", H, source)):
        if depth_limit is not None and d > depth_limit:
            break
        depth.update(dict.fromkeys(layer, d))
    children = [child for _parent, child in edges]
    assert len(children) == len(set(children))
    assert set(children) == set(depth) - {source}
    levels = [depth[child] for child in children]
    assert levels == sorted(levels)
    for parent, child in edges:
        assert H.has_edge(parent, child)
        assert depth[parent] == depth[child] - 1


def assert_same_layers(got, want):
    """NetworkX's layers, each as a set."""
    assert [set(layer) for layer in got] == [set(layer) for layer in want]
    assert all(len(layer) == len(set(layer)) for layer in got)


def rule_edges(G, source, *, reverse=False, depth_limit=None):
    """The tree this backend documents, from NetworkX's depths and the node order alone.

    A node's parent is its neighbor on the level above first in node order; a level's edges
    come by parent, then child, in node order. An oracle that shares no code with the kernel.
    """
    H = G.reverse(copy=False) if reverse and G.is_directed() else G
    order = {node: i for i, node in enumerate(G)}
    depth = nx.single_source_shortest_path_length(H, source, cutoff=depth_limit)
    preds = H.predecessors if H.is_directed() else H.neighbors
    edges = []
    for node, d in depth.items():
        if d > 0:
            parent = min((p for p in preds(node) if depth.get(p) == d - 1), key=order.get)
            edges.append((d, order[parent], order[node], parent, node))
    return [(parent, node) for *_, parent, node in sorted(edges)]


def shuffled(G, seed):
    """`G` with the same nodes in the same order, its edges added in a shuffled order."""
    edges = list(G.edges)
    H = G.__class__()
    H.add_nodes_from(G)
    H.add_edges_from(edges[i] for i in np.random.default_rng(seed).permutation(len(edges)))
    return H


def node_order_differs():
    """Node "q" comes before "p" in node order, and "s" reaches "p" first."""
    return nx.Graph([("q", "z"), ("s", "p"), ("s", "q"), ("p", "x"), ("q", "x")])


def nodes_then_edges():
    """Every row in node order; NetworkX reaches 4 before 3, so its parent of 5 is 4, ours 3."""
    G = nx.Graph()
    G.add_nodes_from(range(6))
    G.add_edges_from([(0, 1), (0, 2), (1, 4), (2, 3), (3, 5), (4, 5)])
    return G


def branched_path():
    """NetworkX's own depth-limit graph: a path with a branch at node 2."""
    G = nx.path_graph(7)
    nx.add_path(G, [2, 7, 8, 9, 10])
    return G


def two_components():
    G = nx.Graph()
    G.add_nodes_from(range(8))
    G.add_edges_from([(0, 5), (0, 6), (1, 7), (2, 3), (3, 4), (5, 7)])
    return G


class _Plain(nx.Graph):
    pass


class _OwnIteration(nx.Graph):
    """Its nodes iterate backward; it reads its edges as NetworkX's Graph does."""

    def __iter__(self):
        return reversed(list(self._node))


# (graph, source). Every one is served, whatever order its edges were added in.
GRAPHS = {
    "path": (lambda: nx.path_graph(6), 0),
    "mid-path source": (lambda: nx.path_graph(7), 3),
    "star": (lambda: nx.star_graph(6), 0),
    "complete": (lambda: nx.complete_graph(5), 0),
    "balanced tree": (lambda: nx.balanced_tree(2, 3), 0),
    "two parents": (lambda: nx.Graph([(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)]), 0),
    "directed": (lambda: nx.DiGraph([(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)]), 0),
    "two components": (two_components, 0),
    "self-loops": (lambda: nx.Graph([(0, 0), (0, 1), (1, 1), (1, 2)]), 0),
    "directed self-loops": (lambda: nx.DiGraph([(0, 0), (0, 1), (1, 2), (2, 2)]), 0),
    "isolated source": (lambda: nx.Graph({0: [], 1: [2]}), 0),
    "single node": (lambda: nx.Graph({"only": []}), "only"),
    "sink source": (lambda: nx.DiGraph([(1, 0), (2, 0), (1, 2)]), 0),
    "node order differs": (node_order_differs, "s"),
    "rows in node order": (nodes_then_edges, 0),
    "branched path": (branched_path, 3),
    "grid": (lambda: nx.grid_2d_graph(4, 4), (0, 0)),
    "shuffled grid": (lambda: shuffled(nx.grid_2d_graph(5, 5), 1), (0, 0)),
    "shuffled path": (lambda: shuffled(nx.path_graph(9), 2), 0),
    "random": (lambda: nx.gnm_random_graph(120, 400, seed=0), 0),
    "random directed": (lambda: nx.gnm_random_graph(120, 400, seed=0, directed=True), 0),
    "a class that defines nothing of its own": (lambda: _Plain(nx.path_graph(5)), 1),
    "a class whose nodes iterate in its own order": (lambda: _OwnIteration(nx.path_graph(5)), 1),
}
DEPTH_LIMITS = pytest.mark.parametrize("depth_limit", [None, 0, 1, 2])
BFS_NAMES = pytest.mark.parametrize("name", ["bfs_edges", "bfs_successors"])
ALL_NAMES = pytest.mark.parametrize("name", ["bfs_edges", "bfs_layers", "bfs_successors"])


@ALL_NAMES
@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_every_graph_is_served(name, graph):
    make, source = GRAPHS[graph]
    assert Dispatcher.can_run(name, (make(), source), {}) is True


@pytest.mark.parametrize("graph", sorted(GRAPHS))
@DEPTH_LIMITS
def test_bfs_edges_is_a_breadth_first_tree(graph, depth_limit):
    make, source = GRAPHS[graph]
    G = make()
    got = ours("bfs_edges", G, source, depth_limit=depth_limit)
    assert_breadth_first_tree(G, source, got, depth_limit=depth_limit)
    assert got == rule_edges(G, source, depth_limit=depth_limit)  # the documented tree


@pytest.mark.parametrize("graph", sorted(GRAPHS))
@DEPTH_LIMITS
def test_bfs_successors_groups_bfs_edges_by_parent(graph, depth_limit):
    make, source = GRAPHS[graph]
    G = make()
    got = ours("bfs_successors", G, source, depth_limit=depth_limit)
    edges = ours("bfs_edges", G, source, depth_limit=depth_limit)
    parents = [parent for parent, _children in got]
    assert len(parents) == len(set(parents))
    assert [(p, c) for p, children in got for c in children] == edges
    if not edges:
        assert got == [(source, [])]  # as NetworkX gives it
    else:
        assert all(children for _parent, children in got)


@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_bfs_layers_are_networkx_s_as_sets(graph):
    make, source = GRAPHS[graph]
    G = make()
    everything = list(G)
    for sources in [source, [source], everything, everything[::-3]]:
        assert_same_layers(ours("bfs_layers", G, sources), theirs("bfs_layers", G, sources))


def test_the_documented_tree_written_out():
    G = node_order_differs()
    assert list(G) == ["q", "z", "s", "p", "x"]
    assert ours("bfs_edges", G, "s") == [("s", "q"), ("s", "p"), ("q", "z"), ("q", "x")]
    assert ours("bfs_successors", G, "s") == [("s", ["q", "p"]), ("q", ["z", "x"])]
    assert ours("bfs_layers", G, "s") == [["s"], ["q", "p"], ["z", "x"]]
    # NetworkX's tree differs: it reaches "p" first, from the order "s" holds them.
    assert theirs("bfs_edges", G, "s") == [("s", "p"), ("s", "q"), ("p", "x"), ("q", "z")]


@pytest.mark.parametrize(
    "sources",
    [[], [5], [5, 5], [0, 7, 3], [3, 0, 3, 7, 0], range(8), "absent", ["absent"]],
    ids=["none", "one", "twice", "several", "repeated", "every node", "a node", "absent"],
)
def test_sources_are_taken_as_networkx_takes_them(sources):
    G = two_components()
    G.add_node("absent")  # a string node, so that "absent" names one
    for H in [G, G.to_directed()]:
        assert_same_layers(ours("bfs_layers", H, sources), theirs("bfs_layers", H, sources))


def test_sources_given_once_as_an_iterator():
    G = nx.path_graph(10)
    assert_same_layers(ours("bfs_layers", G, iter([1, 8])), theirs("bfs_layers", G, [1, 8]))


def test_a_node_that_is_also_a_collection_is_one_source():
    G = nx.Graph()
    G.add_nodes_from([(0, 1), 0, 1])
    G.add_edges_from([((0, 1), 0), (0, 1)])
    assert ours("bfs_layers", G, (0, 1)) == theirs("bfs_layers", G, (0, 1)) == [[(0, 1)], [0], [1]]


def test_the_first_absent_source_is_named():
    G = nx.path_graph(3)
    sources = ["x", 0, "y", "z"]
    with pytest.raises(nx.NetworkXError) as want:
        theirs("bfs_layers", G, sources)
    with pytest.raises(nx.NetworkXError) as got:
        ours("bfs_layers", G, sources)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("depth_limit", [None, 0, 1, 2, 3])
def test_bfs_edges_reverse_walks_against_the_edges(depth_limit):
    D = nx.DiGraph([(0, 1), (1, 3), (2, 4), (3, 4), (0, 2)])
    got = ours("bfs_edges", D, 4, reverse=True, depth_limit=depth_limit)
    assert_breadth_first_tree(D, 4, got, reverse=True, depth_limit=depth_limit)
    assert got == rule_edges(D, 4, reverse=True, depth_limit=depth_limit)
    G = nx.path_graph(5)
    assert ours("bfs_edges", G, 2, reverse=True) == ours("bfs_edges", G, 2)


def test_a_wrong_tree_is_told_from_a_right_one():
    """The checks above fail an answer that is not one."""
    G = nodes_then_edges()
    assert_breadth_first_tree(G, 0, [(0, 1), (0, 2), (1, 4), (2, 3), (3, 5)])
    for wrong in [
        [(0, 1), (0, 2), (1, 4), (2, 3)],  # 5 missing
        [(0, 1), (0, 2), (1, 4), (2, 3), (3, 5), (4, 5)],  # 5 twice
        [(0, 1), (0, 2), (1, 4), (1, 3), (3, 5)],  # no edge 1-3
        [(0, 1), (0, 2), (1, 4), (4, 5), (2, 3)],  # 5 before a node of the level above
    ]:
        with pytest.raises(AssertionError):
            assert_breadth_first_tree(G, 0, wrong)
    with pytest.raises(AssertionError):
        assert_same_layers([[0], [1, 2], [3, 5], [4]], [[0], [1, 2], [3, 4], [5]])


@BFS_NAMES
@pytest.mark.parametrize(("depth_limit", "same_as"), [(2.5, 3), (math.inf, None)])
def test_a_fractional_depth_limit_rounds_up_as_networkx_s_does(name, depth_limit, same_as):
    G = nx.path_graph(6)
    want = list(getattr(nx, name)(G, 0, depth_limit=depth_limit))
    assert ours(name, G, 0, depth_limit=depth_limit) == want  # a path has one tree
    assert want == ours(name, G, 0, depth_limit=same_as)


@BFS_NAMES
def test_an_unhashable_source_raises_type_error_as_networkx_does(name):
    with pytest.raises(TypeError, match="unhashable"):
        next(getattr(nx, name)(nx.path_graph(3), [0], backend="graphblas"))


@BFS_NAMES
def test_an_absent_source_raises_on_the_first_step_as_networkx_does(name):
    calls = getattr(nx, name)(nx.Graph(), 0, backend="graphblas")
    with pytest.raises(nx.NetworkXError):
        next(calls)


@pytest.mark.parametrize(
    ("name", "args", "kwargs"),
    [
        ("bfs_edges", (0,), {"sort_neighbors": sorted}),
        ("bfs_edges", (0, False, None, sorted), {}),
        ("bfs_successors", (0,), {"sort_neighbors": sorted}),
        ("bfs_successors", (0, None, sorted), {}),
    ],
    ids=["bfs_edges", "bfs_edges by position", "bfs_successors", "bfs_successors by position"],
)
def test_sort_neighbors_is_declined(name, args, kwargs):
    G = nx.path_graph(4)
    assert Dispatcher.can_run(name, (G, 0), {"sort_neighbors": None}) is True
    reason = Dispatcher.can_run(name, (G, *args), kwargs)
    assert isinstance(reason, str)
    with pytest.raises(NotImplementedError) as direct:
        list(getattr(nxapi, name)(G, *args, **kwargs))
    assert str(direct.value) == reason


@ALL_NAMES
def test_the_difference_is_in_networkx_s_docs(name):
    from _nx_graphblas import get_info

    assert "differ from NetworkX's" in get_info()["functions"][name]["additional_docs"]


# How each name is called on a graph with node 0, and what NetworkX reads its edges through.
ARGS = {
    "bfs_edges": (0,),
    "bfs_layers": (0,),
    "bfs_successors": (0,),
    "descendants_at_distance": (0, 1),
}
OWN_READERS = [(nx.Graph, attr) for attr in ("neighbors", "adjacency", "__getitem__")] + [
    (nx.DiGraph, attr)
    for attr in ("neighbors", "successors", "predecessors", "in_degree", "adjacency", "__getitem__")
]


def _own(base, attr):
    """A class of `base` that defines `attr` itself, doing what NetworkX's does."""
    method = getattr(base, attr)
    if attr == "in_degree":
        own = property(method.func)
    else:

        def own(self, *args, **kwargs):
            return method(self, *args, **kwargs)

    return type(f"_Own{attr.strip('_').title()}", (base,), {attr: own})


@pytest.mark.parametrize(("base", "attr"), OWN_READERS)
@pytest.mark.parametrize("name", sorted(ARGS))
def test_a_class_that_reads_its_edges_its_own_way_is_declined(name, base, attr):
    G = _own(base, attr)(nx.path_graph(4))
    reason = Dispatcher.can_run(name, (G, *ARGS[name]), {})
    assert isinstance(reason, str)
    assert attr in reason


class _HidesAnEdge(nx.Graph):
    """Its neighbors and its rows leave out the edge 0 - 1, so NetworkX walks a graph without it."""

    def neighbors(self, n):
        return (v for v in self._adj[n] if {n, v} != {0, 1})

    def __getitem__(self, n):
        return {v: d for v, d in self._adj[n].items() if {n, v} != {0, 1}}


def _result(rv):
    return rv if isinstance(rv, set) else list(rv)


@pytest.mark.parametrize("name", sorted(ARGS))
def test_networkx_answers_a_class_whose_edges_hide_one(name):
    """NetworkX reaches nothing from 0; the stored edges, which a conversion reads, reach 3."""
    G = _HidesAnEdge(nx.path_graph(4))
    expected = _result(getattr(nx, name)(G, *ARGS[name], backend="networkx"))
    stored = _result(getattr(nxapi, name)(G, *ARGS[name]))
    assert stored != expected
    config = nx.config.backend_priority
    before, fallback = list(config.algos), nx.config.fallback_to_nx
    config.algos, nx.config.fallback_to_nx = ["graphblas"], False
    try:
        assert _result(getattr(nx, name)(G, *ARGS[name])) == expected
    finally:
        config.algos, nx.config.fallback_to_nx = before, fallback
