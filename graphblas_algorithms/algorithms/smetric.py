from graphblas.semiring import plus_second

from ._helpers import as_graph, undirected_degrees

__all__ = ["s_metric"]


def s_metric(G):
    """The sum over all edges of the product of the degrees at the two ends, a float.

    It is high if the nodes with many edges are joined to each other. It is the plain sum, not
    divided by the greatest one that these degrees allow. A degree counts edges in and out if the
    graph is directed, and a self-loop twice. A Matrix is read as a directed graph. For a symmetric
    one pass `Graph(A)`, or the sum is 8 times as large.
    """
    G = as_graph(G)
    A = G._A
    degrees = G.get_property("total_degrees+") if G.is_directed() else undirected_degrees(G)
    neighbors = plus_second[degrees.dtype](A @ degrees).new()
    total = (degrees * neighbors).reduce().get(0)
    if G.is_directed():
        return float(total)  # a directed edge is stored once, so there is no double count to halve
    if G.get_property("has_self_edges"):
        # an undirected edge is stored twice and a self-loop once, so count each loop's term again
        loops = degrees.dup(mask=G.get_property("diag").S)
        total += (loops @ loops).get(0)
    return total / 2
