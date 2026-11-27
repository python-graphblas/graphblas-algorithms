from graphblas import binary

from ._helpers import undirected_degrees

__all__ = ["s_metric"]


def s_metric(G):
    A = G._A
    if G.is_directed():
        degrees = G.get_property("total_degrees+")
        # a directed edge is stored once, so there is no double count to halve
        return float((binary.first(degrees & A) @ degrees).reduce().get(0))
    degrees = undirected_degrees(G)
    total = (binary.first(degrees & A) @ degrees).reduce().get(0)
    if G.get_property("has_self_edges"):
        # an undirected edge is stored twice and a self-loop once, so count each loop's term again
        loops = degrees.dup(mask=G.get_property("diag").S)
        total += (loops @ loops).get(0)
    return total / 2
