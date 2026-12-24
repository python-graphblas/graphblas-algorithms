"""Graphs that the tests of many functions make."""

import networkx as nx

import graphblas_algorithms as ga


def native(G, **kwargs):
    """The NetworkX graph `G` as a graph of this package, with `kwargs` for `from_networkx`."""
    return (ga.DiGraph if G.is_directed() else ga.Graph).from_networkx(G, **kwargs)


def weighted(edges, cls=nx.Graph):
    """A NetworkX graph with these edges, each `(u, v, weight)`."""
    G = cls()
    G.add_weighted_edges_from(edges)
    return G


def with_weights(G, weights=(1.0, 2.0, 3.5, 0.5), name="cost"):
    """A copy of `G` in which `weights`, in turn and over again, are the edges' `name`."""
    H = G.copy()
    for i, (*_, data) in enumerate(H.edges(data=True)):
        data[name] = weights[i % len(weights)]
    return H


def plus_nodes(G, *nodes):
    """`G` itself, with `nodes` added."""
    G.add_nodes_from(nodes)
    return G


# Directed graphs in which the direction matters
SMALL_DIGRAPHS = {
    "in-star": lambda: nx.DiGraph([(1, 0), (2, 0), (3, 0)]),
    "out-star": lambda: nx.DiGraph([(0, 1), (0, 2), (0, 3)]),
    "path and an isolated node": lambda: plus_nodes(nx.path_graph(4, create_using=nx.DiGraph), 9),
    "diamond": lambda: nx.DiGraph([("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]),
    "in-tree": lambda: nx.balanced_tree(2, 3, create_using=nx.DiGraph).reverse(),
    "cycle with a tail in": lambda: nx.DiGraph([(0, 1), (1, 2), (2, 0), (5, 4), (4, 0)]),
    "self-loops": lambda: nx.DiGraph([(0, 0), (1, 0), (1, 1), (2, 1)]),
    "two pieces": lambda: nx.DiGraph([(1, 0), (3, 2)]),
    "in-frontier empties first": lambda: nx.DiGraph([(0, 1), (1, 2), (3, 2)]),
    "in-frontier empties first, mirrored": lambda: nx.DiGraph([(1, 0), (2, 1), (2, 3)]),
}
DAGS = ["in-star", "out-star", "path and an isolated node", "diamond", "in-tree", "two pieces"]
