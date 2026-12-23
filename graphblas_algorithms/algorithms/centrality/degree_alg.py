from graphblas import Vector

from .._helpers import as_graph, undirected_degrees

__all__ = ["degree_centrality", "in_degree_centrality", "out_degree_centrality"]


def _degree_centrality(G, degrees, name):
    N = len(G)
    rv = Vector(float, size=N, name=name)
    if N <= 1:
        rv << 1
    else:
        s = 1 / (N - 1)
        rv << s * degrees
    return rv


def degree_centrality(G):
    """Each node's degree as a share of `n - 1`, the number of other nodes.

    A float Vector in which a missing entry is 0. A self-loop counts twice, and a directed graph's
    edges count at both ends, so a value can pass 1. In a graph of one node the value is 1.

    A Matrix is read as a directed graph. For a symmetric one pass `Graph(A)`, or the values double.
    """
    G = as_graph(G)
    if G.is_directed():
        degrees = G.get_property("total_degrees+")
    else:
        degrees = undirected_degrees(G)
    return _degree_centrality(G, degrees, "degree_centrality")


def in_degree_centrality(G):
    """Each node's number of incoming edges as a share of `n - 1`, the number of other nodes.

    A float Vector in which a missing entry is 0. In a graph of one node the value is 1.
    """
    G = as_graph(G)
    degrees = G.get_property("column_degrees+")
    return _degree_centrality(G, degrees, "in_degree_centrality")


def out_degree_centrality(G):
    """Each node's number of outgoing edges as a share of `n - 1`, the number of other nodes.

    A float Vector in which a missing entry is 0. In a graph of one node the value is 1.
    """
    G = as_graph(G)
    degrees = G.get_property("row_degrees+")
    return _degree_centrality(G, degrees, "out_degree_centrality")
