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


# bfs_edges and bfs_successors build a breadth-first tree, and a graph can have several.
# NetworkX's follows the order each node's edges were added, which a matrix does not keep;
# this backend gives a node the parent on the level above that is first in node order, and
# yields a level by parent and then by child. `rule_edges` derives that tree from NetworkX's
# depths and the node order alone, an oracle that shares no code with the kernel.


def ours(name, G, source, **kwargs):
    return list(getattr(nx, name)(G, source, **kwargs, backend="graphblas"))


def rule_edges(G, source, *, reverse=False, depth_limit=None):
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


def rule_successors(G, source, **kwargs):
    groups = {source: []}
    for parent, child in rule_edges(G, source, **kwargs):
        groups.setdefault(parent, []).append(child)
    return [(parent, children) for parent, children in groups.items() if children] or [(source, [])]


def assert_breadth_first_tree(G, source, edges, *, depth_limit=None):
    """Each node once, at its depth, under a neighbor one level up: NetworkX's depths."""
    depth = nx.single_source_shortest_path_length(G, source, cutoff=depth_limit)
    children = [child for _parent, child in edges]
    assert sorted(children, key=repr) == sorted((v for v in depth if v != source), key=repr)
    for parent, child in edges:
        assert G.has_edge(parent, child)
        assert depth[parent] == depth[child] - 1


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


# (graph, source). NetworkX's sequence equals ours on the first group, which the tests assert.
SAME_AS_NETWORKX = {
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
}
OTHER_TREE = {
    "node order differs": (node_order_differs, "s"),
    "adjacency in node order": (nodes_then_edges, 0),
    "grid": (lambda: nx.grid_2d_graph(4, 4), (0, 0)),
    "random": (lambda: nx.gnm_random_graph(120, 400, seed=0), 0),
    "random directed": (lambda: nx.gnm_random_graph(120, 400, seed=0, directed=True), 0),
}
# The same tree in another order: NetworkX walks a level's parents in the order it reached them.
OTHER_ORDER = {"branched path": (branched_path, 3)}
GRAPHS = SAME_AS_NETWORKX | OTHER_TREE | OTHER_ORDER
DEPTH_LIMITS = pytest.mark.parametrize("depth_limit", [None, 0, 1, 2])
BFS_NAMES = pytest.mark.parametrize("name", ["bfs_edges", "bfs_successors"])


@pytest.mark.parametrize("graph", sorted(GRAPHS))
@DEPTH_LIMITS
def test_bfs_edges_is_the_documented_tree(graph, depth_limit):
    make, source = GRAPHS[graph]
    G = make()
    got = ours("bfs_edges", G, source, depth_limit=depth_limit)
    assert got == rule_edges(G, source, depth_limit=depth_limit)
    assert_breadth_first_tree(G, source, got, depth_limit=depth_limit)


@pytest.mark.parametrize("graph", sorted(GRAPHS))
@DEPTH_LIMITS
def test_bfs_successors_groups_the_tree_by_parent(graph, depth_limit):
    make, source = GRAPHS[graph]
    G = make()
    got = ours("bfs_successors", G, source, depth_limit=depth_limit)
    assert got == rule_successors(G, source, depth_limit=depth_limit)


@BFS_NAMES
@pytest.mark.parametrize("graph", sorted(SAME_AS_NETWORKX))
@DEPTH_LIMITS
def test_the_same_sequence_as_networkx_where_the_trees_agree(name, graph, depth_limit):
    make, source = SAME_AS_NETWORKX[graph]
    G = make()
    want = list(getattr(nx, name)(G, source, depth_limit=depth_limit))
    assert ours(name, G, source, depth_limit=depth_limit) == want


@pytest.mark.parametrize("graph", sorted(OTHER_TREE | OTHER_ORDER))
def test_another_tree_or_order_with_networkx_s_depths(graph):
    make, source = (OTHER_TREE | OTHER_ORDER)[graph]
    G = make()
    got, theirs = ours("bfs_edges", G, source), list(nx.bfs_edges(G, source))
    assert (set(got) == set(theirs)) is (graph in OTHER_ORDER)
    assert got != theirs
    assert_breadth_first_tree(G, source, got)


def test_the_documented_tree_written_out():
    G = node_order_differs()
    assert list(G) == ["q", "z", "s", "p", "x"]
    assert ours("bfs_edges", G, "s") == [("s", "q"), ("s", "p"), ("q", "z"), ("q", "x")]
    assert ours("bfs_successors", G, "s") == [("s", ["q", "p"]), ("q", ["z", "x"])]


@pytest.mark.parametrize("depth_limit", [None, 0, 1, 2, 3])
def test_bfs_edges_reverse_walks_against_the_edges(depth_limit):
    D = nx.DiGraph([(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)])
    got = ours("bfs_edges", D, 4, reverse=True, depth_limit=depth_limit)
    assert got == rule_edges(D, 4, reverse=True, depth_limit=depth_limit)
    assert got == list(nx.bfs_edges(D, 4, reverse=True, depth_limit=depth_limit))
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
