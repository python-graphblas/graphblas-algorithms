from graphblas import binary, select
from graphblas.semiring import any_pair

__all__ = ["edge_boundary", "node_boundary"]


def edge_boundary(G, nbunch1, nbunch2=None, *, is_weighted=False):
    """The edges between two sets of nodes, each with its end in `nbunch1` as its row.

    `nbunch2` is by default every node not in `nbunch1`. An undirected edge appears once, even
    with both ends in both sets. Only the edges out of `nbunch1` appear for a directed graph; as
    in NetworkX, those out of a node in both sets may end in either.
    """
    if nbunch2 is None:
        nbunch2 = (~nbunch1.S).new()
    A = G._A
    # Typed by the matrix, so that the values of the sets do not change the type of the weights
    keep_right = binary.second[A.dtype] if is_weighted else binary.pair
    keep_left = binary.first[A.dtype] if is_weighted else binary.pair
    B = keep_left(keep_right(nbunch1 & A).new() & nbunch2).new(name="boundary")
    both = binary.pair(nbunch1 & nbunch2).new()
    if both.nvals:
        if G.is_directed():
            B << keep_left(B | keep_left(keep_right(both & A).new() & nbunch1))
        else:
            within = binary.pair(binary.pair(both & A).new() & both).new()
            repeated = select.tril(within, -1).new()
            B(~repeated.S, replace=True) << B
    return B


def node_boundary(G, nbunch1, *, mask=None):
    """The nodes outside a set that an edge from the set leads to.

    `nbunch1` is a Vector with an entry for each node of the set, whatever its value, and so is the
    result for the nodes found. `mask`, such as `v.S`, says which nodes to look at; by default all.
    """
    if mask is None:
        mask = ~nbunch1.S
    else:
        mask = mask & (~nbunch1.S)
    bdy = any_pair(nbunch1 @ G._A).new(mask=mask, name="boundary")
    return bdy
