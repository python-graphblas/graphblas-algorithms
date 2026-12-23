"""The dfs names against NetworkX's.

Which neighbor a search takes first is arbitrary. Ours takes them in node order, so NetworkX has to
give the same answer when `sort_neighbors` asks it for that order.
"""

import networkx as nx
import numpy as np
import pytest

import graphblas_algorithms as ga
from graphblas_algorithms.algorithms.traversal import depth_first_search
from graphblas_algorithms.interface import Dispatcher

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def _random(n, m, seed, directed, *more):
    G = nx.gnm_random_graph(n, m, seed=seed, directed=directed)
    G.add_edges_from(more)
    order = np.random.default_rng(seed).permutation(n).tolist()  # not the order of the labels
    H = G.__class__()
    H.add_nodes_from(f"n{i}" for i in order)
    H.add_edges_from((f"n{u}", f"n{v}") for u, v in G.edges)
    return H


def _hubs():
    """Two nodes with more neighbors than one piece of a row holds, and paths among those."""
    G = nx.star_graph(200)
    nx.add_star(G, [300, *range(50, 190)])
    nx.add_path(G, range(120, 150))
    return nx.relabel_nodes(G, str)


GRAPHS = {
    "undirected": lambda: _random(30, 45, 1, False, (3, 3), (4, 4)),
    "directed": lambda: _random(30, 60, 2, True, (3, 3), (4, 5), (5, 4)),
    "in pieces": lambda: _random(30, 18, 3, False),
    "in pieces, directed": lambda: _random(30, 25, 4, True),
    "hubs": _hubs,
    "no edges": lambda: nx.empty_graph(3),
}
NAMES = pytest.mark.parametrize("name", depth_first_search.__all__)


def as_built_in(rv):
    if isinstance(rv, ga.DiGraph):
        rv = rv.to_networkx()
    if isinstance(rv, nx.Graph):
        return set(rv), set(rv.edges)
    if isinstance(rv, dict):
        return list(rv.items())
    return list(rv)


@NAMES
@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("depth_limit", [None, 1, 2.5, 4])
@pytest.mark.parametrize("reverse", [None, False, True])
def test_a_search_takes_neighbors_in_node_order_or_as_sorted(name, graph, depth_limit, reverse):
    G = GRAPHS[graph]()
    H = (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G)
    place = {node: i for i, node in enumerate(G)}

    def in_order(neighbors):
        return sorted(neighbors, key=place.get, reverse=bool(reverse))

    func = getattr(nx, name)
    for source in (None, list(G)[1]):
        want = func(G, source, depth_limit, sort_neighbors=in_order, backend="networkx")
        got = func(H, source, depth_limit, sort_neighbors=None if reverse is None else in_order)
        assert as_built_in(got) == as_built_in(want)


def test_scipy_gets_no_long_row(monkeypatch):
    """It reads a row again for each child, so a star of 200,000 nodes would take seconds."""
    lengths = []
    scipy_graph = depth_first_search.scipy_graph
    monkeypatch.setattr(
        depth_first_search,
        "scipy_graph",
        lambda indptr, indices: lengths.extend(np.diff(indptr)) or scipy_graph(indptr, indices),
    )
    G = ga.Graph.from_networkx(nx.star_graph(1000))
    assert list(ga.algorithms.dfs_preorder_nodes(G)) == list(range(1001))
    assert 1 < max(lengths) <= depth_first_search._LONGEST_ROW + 1


def test_a_depth_limit_of_0_goes_nowhere():
    """NetworkX takes it for 1 here, though not in `bfs_edges`."""
    G = ga.Graph.from_networkx(nx.path_graph(3))
    assert list(nx.dfs_edges(G, 1, depth_limit=0)) == []
    assert list(nx.dfs_preorder_nodes(G, 1, depth_limit=0)) == [1]
    assert list(nx.dfs_labeled_edges(G, 1, 0)) == [(1, 1, "forward"), (1, 1, "reverse")]


@NAMES
def test_a_graph_without_nodes(name):
    G = nx.DiGraph()
    assert as_built_in(getattr(nx, name)(G, backend="graphblas")) == as_built_in(
        getattr(nx, name)(G)
    )


@NAMES
@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_a_source_that_is_not_a_node(name, cls):
    G = cls([(0, 1)])
    for backend in ("networkx", "graphblas"):
        with pytest.raises(nx.NetworkXError, match=r"The node absent is not in the (di)?graph\."):
            as_built_in(getattr(nx, name)(G, "absent", backend=backend))
        with pytest.raises(TypeError, match="unhashable"):
            as_built_in(getattr(nx, name)(G, [0], backend=backend))


def test_networkx_keeps_the_searches_that_step_in_python():
    G = nx.path_graph(1000)
    for name in depth_first_search.__all__:
        in_python = name == "dfs_labeled_edges"
        assert (Dispatcher.should_run(name, (G, 0), {}) is True) != in_python
        assert Dispatcher.should_run(name, (G, 0, 2), {}) is not True
        assert Dispatcher.should_run(name, (G,), {"sort_neighbors": sorted}) is not True


def test_a_tree_to_a_depth_is_networkx_s_when_no_backend_is_named():
    G = nx.path_graph(1000)
    with nx.config.backend_priority(generators=["graphblas"]):
        assert isinstance(nx.dfs_tree(G, 0), ga.DiGraph)
        assert isinstance(nx.dfs_tree(G, 0, depth_limit=2), nx.DiGraph)
