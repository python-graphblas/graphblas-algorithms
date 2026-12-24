from graphblas import binary, select
from graphblas.semiring import any_pair

from ._helpers import as_graph, as_set, axb_options

__all__ = ["edge_boundary", "node_boundary"]


def edge_boundary(G, S, T=None, *, weighted=False):
    """The edges between two sets of nodes, each with its end in `S` as its row.

    A Matrix with 1 at each such edge or, with `weighted`, its weight. A set is a Vector with an
    entry for each of its nodes; in a BOOL Vector, False means not in the set. Group `k` of a Vector
    `labels` is `(labels == k).new()`; `labels` itself is every node. `T` is by default every node
    not in `S`. An undirected edge appears once, even with both ends in both sets. Only the edges
    out of `S` appear for a directed graph; as in NetworkX, those out of a node in both sets may end
    in either.
    """
    G = as_graph(G)
    S, T = as_set(G, S), as_set(G, T, "T")
    if T is None:
        T = (~S.S).new()
    A = G._A
    # Typed by the matrix, so that the values of the sets do not change the type of the weights
    keep_right = binary.second[A.dtype] if weighted else binary.pair
    keep_left = binary.first[A.dtype] if weighted else binary.pair
    B = keep_left(keep_right(S & A).new() & T).new(name="boundary")
    both = binary.pair(S & T).new()
    if both.nvals:
        if G.is_directed():
            B << keep_left(B | keep_left(keep_right(both & A).new() & S))
        else:
            within = binary.pair(binary.pair(both & A).new() & both).new()
            repeated = select.tril(within, -1).new()
            B(~repeated.S, replace=True) << B
    return B


def node_boundary(G, S, *, mask=None):
    """The nodes outside a set that an edge from the set leads to.

    A set is a Vector with an entry for each of its nodes; in a BOOL Vector, False means not in the
    set. The result is one too: only which nodes have an entry matters. Give a Matrix with a row for
    each set to get one back. `mask`, such as `v.S`, says which nodes to answer for; by default all.
    """
    G = as_graph(G)
    S = as_set(G, S, many=True)
    if mask is None:
        mask = ~S.S
    else:
        mask = mask & (~S.S)
    return any_pair(S @ G._A).new(mask=mask, name="boundary", **axb_options(mask))
