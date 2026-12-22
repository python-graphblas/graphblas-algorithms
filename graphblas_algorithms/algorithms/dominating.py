from graphblas.semiring import any_pair

from ._helpers import as_set

__all__ = ["is_dominating_set"]


def is_dominating_set(G, S):
    """Whether every node is in a set or has an edge from a node in it.

    A set is a Vector with an entry for each of its nodes; in a BOOL Vector, False means not in the
    set. In a directed graph, an edge to a node in the set does not help.
    """
    S = as_set(S)
    nbrs = any_pair[bool](S @ G._A).new(mask=~S.S)  # A or A.T?
    return nbrs.size - S.nvals - nbrs.nvals == 0
