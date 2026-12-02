"""The bfs names against NetworkX."""

import math

import networkx as nx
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
    with pytest.raises(nx.NetworkXError) as theirs:
        CALLS[name](G)
    with pytest.raises(nx.NetworkXError) as ours:
        CALLS[name](G, backend="graphblas")
    assert str(ours.value) == str(theirs.value)


# bfs_edges and bfs_successors build a breadth-first tree, and a graph can have several, each
# yielded in more than one order. NetworkX's follows the order each node's edges were added, which
# a matrix does not keep, so these tests check that what is yielded is a breadth-first tree with
# NetworkX's nodes and depths, in level order, and not which one.


def ours(name, G, source, **kwargs):
    return list(getattr(nx, name)(G, source, **kwargs, backend="graphblas"))


def networkx_depths(G, source, *, reverse=False, depth_limit=None):
    """Each node's depth in NetworkX's own tree, the source's 0."""
    depth = {source: 0}
    for parent, child in nx.bfs_edges(
        G, source, reverse=reverse, depth_limit=depth_limit, backend="networkx"
    ):
        depth[child] = depth[parent] + 1
    return depth


def assert_breadth_first_tree(G, source, edges, *, reverse=False, depth_limit=None):
    """`edges` is a breadth-first tree from `source` with NetworkX's nodes and depths.

    Each node NetworkX reaches within `depth_limit` but the source is a child exactly once, under
    a parent already reached, one level up and joined to it by an edge in the walk's direction;
    the levels come in order.
    """
    want = networkx_depths(G, source, reverse=reverse, depth_limit=depth_limit)
    depth = {source: 0}
    for parent, child in edges:
        assert parent in depth, (parent, child)  # reached before its children
        assert child not in depth, (parent, child)  # once
        assert (
            G.has_edge(child, parent) if reverse and G.is_directed() else G.has_edge(parent, child)
        )
        depth[child] = depth[parent] + 1
    assert depth == want
    levels = [depth[child] for _parent, child in edges]
    assert levels == sorted(levels)


def assert_grouped_by_parent(G, source, groups, *, depth_limit=None):
    """`bfs_successors`: a breadth-first tree, each parent once with all its children.

    `[(source, [])]` when the source has no children, as NetworkX gives.
    """
    if networkx_depths(G, source, depth_limit=depth_limit) == {source: 0}:
        assert groups == [(source, [])]
        return
    parents = [parent for parent, _children in groups]
    assert len(set(parents)) == len(parents)
    assert all(children for _parent, children in groups)
    edges = [(parent, child) for parent, children in groups for child in children]
    assert_breadth_first_tree(G, source, edges, depth_limit=depth_limit)
    depth = networkx_depths(G, source, depth_limit=depth_limit)
    assert [depth[p] for p in parents] == sorted(depth[p] for p in parents)


def node_order_differs():
    """Node "q" comes before "p" in node order, and "s" reaches "p" first."""
    return nx.Graph([("q", "z"), ("s", "p"), ("s", "q"), ("p", "x"), ("q", "x")])


def nodes_then_edges():
    """Every adjacency already in node order; NetworkX still gives 5 the parent 4, we 3."""
    G = nx.Graph()
    G.add_nodes_from(range(6))
    G.add_edges_from([(0, 1), (0, 2), (1, 4), (2, 3), (3, 5), (4, 5)])
    return G


def branched_path():
    """NetworkX's own depth-limit graph: a path with a branch at node 2."""
    G = nx.path_graph(7)
    nx.add_path(G, [2, 7, 8, 9, 10])
    return G


def interleaved():
    """Node 0's children are 1 and 2; 1's are 3 and 5, and 2's is 4, which comes between."""
    G = nx.Graph()
    G.add_nodes_from(range(6))
    G.add_edges_from([(0, 1), (0, 2), (1, 3), (1, 5), (2, 4)])
    return G


# (graph, source)
GRAPHS = {
    "path": (lambda: nx.path_graph(6), 0),
    "mid-path source": (lambda: nx.path_graph(7), 3),
    "star": (lambda: nx.star_graph(6), 0),
    "complete": (lambda: nx.complete_graph(5), 0),
    "balanced tree": (lambda: nx.balanced_tree(2, 3), 0),
    "two parents": (lambda: nx.Graph([(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)]), 0),
    "directed": (lambda: nx.DiGraph([(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)]), 0),
    "disconnected": (lambda: nx.Graph([(0, 1), (2, 3)]), 0),
    "self-loops": (lambda: nx.Graph([(0, 0), (0, 1), (1, 1), (1, 2)]), 0),
    "directed self-loops": (lambda: nx.DiGraph([(0, 0), (0, 1), (1, 2), (2, 2)]), 0),
    "isolated source": (lambda: nx.Graph({0: [], 1: [2]}), 0),
    "single node": (lambda: nx.Graph({"only": []}), "only"),
    "sink source": (lambda: nx.DiGraph([(1, 0), (2, 0), (1, 2)]), 0),
    "node order differs": (node_order_differs, "s"),
    "adjacency in node order": (nodes_then_edges, 0),
    "interleaved children": (interleaved, 0),
    "grid": (lambda: nx.grid_2d_graph(4, 4), (0, 0)),
    "random": (lambda: nx.gnm_random_graph(120, 400, seed=0), 0),
    "random directed": (lambda: nx.gnm_random_graph(120, 400, seed=0, directed=True), 0),
    "branched path": (branched_path, 3),
}
DEPTH_LIMITS = pytest.mark.parametrize("depth_limit", [None, 0, 1, 2])
BFS_NAMES = pytest.mark.parametrize("name", ["bfs_edges", "bfs_successors"])


@pytest.mark.parametrize("graph", sorted(GRAPHS))
@DEPTH_LIMITS
def test_bfs_edges_is_a_breadth_first_tree(graph, depth_limit):
    make, source = GRAPHS[graph]
    G = make()
    got = ours("bfs_edges", G, source, depth_limit=depth_limit)
    assert_breadth_first_tree(G, source, got, depth_limit=depth_limit)


@pytest.mark.parametrize("graph", sorted(GRAPHS))
@DEPTH_LIMITS
def test_bfs_successors_groups_the_tree_by_parent(graph, depth_limit):
    make, source = GRAPHS[graph]
    G = make()
    got = ours("bfs_successors", G, source, depth_limit=depth_limit)
    assert_grouped_by_parent(G, source, got, depth_limit=depth_limit)
    edges = ours("bfs_edges", G, source, depth_limit=depth_limit)
    assert {(p, c) for p, children in got for c in children} == set(edges)


@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_another_tree_or_order_with_networkx_s_depths(graph):
    """NetworkX's own sequences pass the same checks, so they ask for no more than a BFS."""
    make, source = GRAPHS[graph]
    G = make()
    assert_breadth_first_tree(G, source, ours("bfs_edges", G, source))
    assert_breadth_first_tree(G, source, list(nx.bfs_edges(G, source, backend="networkx")))
    want = list(nx.bfs_successors(G, source, backend="networkx"))
    assert_grouped_by_parent(G, source, want)


def test_the_documented_tree_written_out():
    G = node_order_differs()
    assert list(G) == ["q", "z", "s", "p", "x"]
    assert ours("bfs_edges", G, "s") == [("s", "q"), ("s", "p"), ("q", "z"), ("q", "x")]
    assert ours("bfs_successors", G, "s") == [("s", ["q", "p"]), ("q", ["z", "x"])]
    # A level comes by child; a parent's children need not come together, as in NetworkX.
    G = interleaved()
    assert ours("bfs_edges", G, 0) == [(0, 1), (0, 2), (1, 3), (2, 4), (1, 5)]
    assert list(nx.bfs_edges(G, 0, backend="networkx")) == [(0, 1), (0, 2), (1, 3), (1, 5), (2, 4)]
    assert ours("bfs_successors", G, 0) == [(0, [1, 2]), (1, [3, 5]), (2, [4])]


def test_bfs_successors_yields_the_source_as_given():
    G = nx.Graph([(1, 2), (2, 3)])
    want = list(nx.bfs_successors(G, 1.0, backend="networkx"))
    got = ours("bfs_successors", G, 1.0)
    assert got == want
    assert [type(parent) for parent, _ in got] == [type(parent) for parent, _ in want]
    assert ours("bfs_successors", G, 1.0, depth_limit=0) == [(1.0, [])]
    assert type(ours("bfs_successors", G, 1.0, depth_limit=0)[0][0]) is float


@pytest.mark.parametrize("depth_limit", [None, 0, 1, 2, 3])
def test_bfs_edges_reverse_walks_against_the_edges(depth_limit):
    D = nx.DiGraph([(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (5, 2)])
    got = ours("bfs_edges", D, 4, reverse=True, depth_limit=depth_limit)
    assert_breadth_first_tree(D, 4, got, reverse=True, depth_limit=depth_limit)
    assert_breadth_first_tree(D.reverse(), 4, got, depth_limit=depth_limit)
    G = nx.path_graph(5)
    assert ours("bfs_edges", G, 2, reverse=True) == ours("bfs_edges", G, 2)


@BFS_NAMES
@pytest.mark.parametrize(("depth_limit", "same_as"), [(2.5, 3), (math.inf, None)])
def test_a_fractional_depth_limit_rounds_up_as_networkx_s_does(name, depth_limit, same_as):
    G = nx.path_graph(6)
    want = list(getattr(nx, name)(G, 0, depth_limit=depth_limit))
    assert ours(name, G, 0, depth_limit=depth_limit) == want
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


@BFS_NAMES
def test_the_tree_s_difference_is_in_networkx_s_docs(name):
    from _nx_graphblas import get_info

    assert get_info()["functions"][name].get("additional_docs")
