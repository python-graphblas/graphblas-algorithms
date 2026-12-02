from graphblas import binary
from graphblas.semiring import any_pair

__all__ = ["edge_boundary", "node_boundary"]


def edge_boundary(G, nbunch1, nbunch2=None, *, is_weighted=False):
    if is_weighted:
        B = binary.second(nbunch1 & G._A).new(name="boundary")
    else:
        B = binary.pair(nbunch1 & G._A).new(name="boundary")
    keep = binary.first if is_weighted else binary.pair
    if nbunch2 is None:
        # Default nbunch2 is the complement of nbunch1. Only a node with an edge into it can end
        # a boundary edge, so its degrees stand in for it, which keeps hypersparse data small:
        # the in-degrees when directed, since a node with no out-edges can end one.
        degrees = "column_degrees+" if G.is_directed() else "row_degrees+"
        B << keep(B & G.get_property(degrees, mask=~nbunch1.S))
        return B
    # NetworkX keeps an edge (u, v) out of nbunch1 when v is in nbunch2, or when v is in nbunch1
    # and u is in nbunch2.
    inside = keep(B & nbunch1).new()
    B << keep(B & nbunch2)
    if G.is_directed():
        B << binary.first(B | (binary.second if is_weighted else binary.pair)(nbunch2 & inside))
    else:
        # Here an edge with both ends in nbunch1 can come both ways; NetworkX names it once.
        # Keep it from its end first in node order.
        twice = binary.pair(nbunch2 & inside.select("tril", -1).new()).new()
        B(~twice.S, replace=True) << B
    return B


def node_boundary(G, nbunch1, *, mask=None):
    if mask is None:
        mask = ~nbunch1.S
    else:
        mask = mask & (~nbunch1.S)
    bdy = any_pair(nbunch1 @ G._A).new(mask=mask, name="boundary")
    return bdy
