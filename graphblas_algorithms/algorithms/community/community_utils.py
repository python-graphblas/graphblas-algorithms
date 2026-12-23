from graphblas import monoid

from .._helpers import as_graph, as_memberships

__all__ = ["is_cover", "is_partition"]


def is_cover(G, S):
    """True if `S`, a node-by-community matrix, names every node of `G`.

    0 or False in `S` is the same as a missing entry. `S` may also be a Vector with the label of
    each node's community.
    """
    G = as_graph(G)
    return as_memberships(G, S).reduce_rowwise(monoid.any).new().nvals == len(G)


def is_partition(G, S):
    """True if `S` names every node of `G` exactly once.

    `S` is a node-by-community matrix whose entry counts how many times a community names a node.
    0 or False in `S` is the same as a missing entry. `S` may also be a Vector with the label of
    each node's community, which is a partition if every node has one.
    """
    G = as_graph(G)
    named = as_memberships(G, S).reduce_rowwise(monoid.plus).new()
    return named.nvals == len(G) and named.reduce(monoid.plus).get(0) == len(G)
