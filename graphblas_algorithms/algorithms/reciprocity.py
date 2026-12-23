from graphblas import binary

from ._helpers import as_graph
from .exceptions import EmptyGraphError

__all__ = ["overall_reciprocity", "reciprocity"]


def reciprocity(G, *, mask=None):
    """The share of each node's edges, in and out, that have an edge the other way.

    A float Vector with no entry for a node without edges. `mask`, such as `v.S`, says which nodes
    to answer for; by default all. A self-loop counts as its own edge the other way here, and not in
    `overall_reciprocity`.
    """
    G = as_graph(G)
    overlap, total_degrees = G.get_properties("recip_degrees+ total_degrees+", mask=mask)
    return binary.truediv(2 * overlap | total_degrees, left_default=0, right_default=0).new(
        name="reciprocity"
    )


def overall_reciprocity(G):
    """The share of a directed graph's edges that have an edge the other way.

    A self-loop counts as an edge without one. Raises EmptyGraphError if there are no edges.
    """
    G = as_graph(G)
    n_all_edge = G._A.nvals
    if n_all_edge == 0:
        raise EmptyGraphError("Not defined for empty graphs")
    n_overlap_edges, has_self_edges = G.get_properties("total_recip+ has_self_edges")
    if has_self_edges:
        n_overlap_edges -= G.get_property("diag").nvals
    return n_overlap_edges / n_all_edge
