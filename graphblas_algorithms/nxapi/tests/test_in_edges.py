"""Names that walk a directed graph's in-edges, against NetworkX where direction matters."""

import networkx as nx
import pytest

pytestmark = pytest.mark.filterwarnings("ignore:Note. conversions to backend graphs")


def plus_node(G, node):
    G.add_node(node)
    return G


GRAPHS = {
    "in-star": lambda: nx.DiGraph([(1, 0), (2, 0), (3, 0)]),
    "out-star": lambda: nx.DiGraph([(0, 1), (0, 2), (0, 3)]),
    "path and an isolated node": lambda: plus_node(nx.path_graph(4, create_using=nx.DiGraph), 9),
    "diamond": lambda: nx.DiGraph([("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]),
    "in-tree": lambda: nx.balanced_tree(2, 3, create_using=nx.DiGraph).reverse(),
    "cycle with a tail in": lambda: nx.DiGraph([(0, 1), (1, 2), (2, 0), (5, 4), (4, 0)]),
    "self-loops": lambda: nx.DiGraph([(0, 0), (1, 0), (1, 1), (2, 1)]),
    "two pieces": lambda: nx.DiGraph([(1, 0), (3, 2)]),
    "in-frontier empties first": lambda: nx.DiGraph([(0, 1), (1, 2), (3, 2)]),
    "in-frontier empties first, mirrored": lambda: nx.DiGraph([(1, 0), (2, 1), (2, 3)]),
}
DAGS = ["in-star", "out-star", "path and an isolated node", "diamond", "in-tree", "two pieces"]


@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_has_path(graph):
    G = GRAPHS[graph]()
    for s in G:
        for t in G:
            assert nx.has_path(G, s, t, backend="graphblas") == nx.has_path(G, s, t), (s, t)


@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_is_weakly_connected(graph):
    G = GRAPHS[graph]()
    assert nx.is_weakly_connected(G, backend="graphblas") == nx.is_weakly_connected(G)


@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_ancestors(graph):
    G = GRAPHS[graph]()
    for t in G:
        assert set(nx.ancestors(G, t, backend="graphblas")) == nx.ancestors(G, t)


@pytest.mark.parametrize("cutoff", [0, 1, 1.5, 3, None])
@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_lengths_with_cutoff(graph, cutoff):
    G = GRAPHS[graph]()
    for t in G:
        for func in [nx.single_target_shortest_path_length, nx.single_source_shortest_path_length]:
            got = func(G, t, cutoff=cutoff, backend="graphblas")
            assert dict(got) == dict(func(G, t, cutoff=cutoff))
    got = nx.all_pairs_shortest_path_length(G, cutoff, backend="graphblas")
    assert dict(got) == dict(nx.all_pairs_shortest_path_length(G, cutoff))


def depths(G, source, edges):
    """Depth of each node reached by a tree of `edges` grown from `source`."""
    depth = {source: 0}
    for u, v in edges:
        depth[v] = depth[u] + 1
    return depth


@pytest.mark.parametrize("graph", sorted(GRAPHS))
def test_bfs_edges_reverse(graph):
    # Which parent a node gets may differ from NetworkX; the nodes reached and their depths may not.
    G = GRAPHS[graph]()
    for s in G:
        got = nx.bfs_edges(G, s, reverse=True, backend="graphblas")
        assert depths(G, s, list(got)) == depths(G, s, nx.bfs_edges(G, s, reverse=True)), s


@pytest.mark.parametrize("graph", DAGS)
def test_lowest_common_ancestor(graph):
    G = GRAPHS[graph]()
    for u in G:
        for v in G:
            got = nx.lowest_common_ancestor(G, u, v, backend="graphblas")
            assert got == nx.lowest_common_ancestor(G, u, v), (u, v)
