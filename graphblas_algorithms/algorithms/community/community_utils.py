from graphblas import monoid

__all__ = ["is_cover", "is_partition"]


def is_cover(G, S):
    """True if `S`, a node-by-community matrix, names every node of `G`."""
    return S.reduce_rowwise(monoid.any).new().nvals == len(G)


def is_partition(G, S):
    """True if `S` names every node of `G` exactly once.

    `S` is a node-by-community matrix whose entry counts how many times a community names a node.
    """
    named = S.reduce_rowwise(monoid.plus).new()
    return named.nvals == len(G) and named.reduce(monoid.plus).get(0) == len(G)
