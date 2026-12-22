from graphblas.semiring import plus_second

from ._helpers import undirected_degrees

__all__ = ["s_metric"]


def s_metric(G):
    A = G._A
    degrees = G.get_property("total_degrees+") if G.is_directed() else undirected_degrees(G)
    neighbors = plus_second(A @ degrees).new()
    total = (degrees * neighbors).reduce().get(0)
    if G.is_directed():
        return float(total)  # a directed edge is stored once, so there is no double count to halve
    if G.get_property("has_self_edges"):
        # an undirected edge is stored twice and a self-loop once, so count each loop's term again
        loops = degrees.dup(mask=G.get_property("diag").S)
        total += (loops @ loops).get(0)
    return total / 2
