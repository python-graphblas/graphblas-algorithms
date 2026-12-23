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
