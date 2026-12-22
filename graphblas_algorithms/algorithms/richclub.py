import numpy as np
from graphblas import Vector

from ._helpers import as_undirected_graph

__all__ = ["rich_club_coefficient"]


def rich_club_coefficient(G):
    """How many of the pairs of nodes with a degree above `k` are joined by an edge, for each `k`.

    The Vector has the fraction for each `k` from 0, for as long as there are two such nodes. `G` is
    undirected, and its self-loops are ignored.

    High degrees alone make the fraction grow with `k`. To see whether there is more to it, divide
    by the same for `rewire(G)`.
    """
    G = as_undirected_graph(G, values=False)
    degrees = G.get_property("degrees-").to_dense(fill_value=0, dtype=np.int64)
    nodes = len(G) - np.cumsum(np.bincount(degrees))
    nodes = nodes[nodes >= 2]
    # An edge is among the nodes with a degree above `k` if both of its ends are
    rows, cols, _ = G.get_property("U-").to_coo(values=False)
    smaller = np.minimum(degrees[rows], degrees[cols])
    edges = smaller.size - np.cumsum(np.bincount(smaller, minlength=nodes.size))[: nodes.size]
    return Vector.from_dense(2 * edges / (nodes * (nodes - 1)), name="rich_club_coefficient")
