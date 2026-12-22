from graphblas.semiring import any_pair

__all__ = ["is_dominating_set"]


def is_dominating_set(G, nbunch):
    """Whether every node is in a set or has an edge from a node in it.

    `nbunch` is a Vector with an entry for each node of the set, whatever its value. In a directed
    graph, an edge to a node in the set does not help.
    """
    nbrs = any_pair[bool](nbunch @ G._A).new(mask=~nbunch.S)  # A or A.T?
    return nbrs.size - nbunch.nvals - nbrs.nvals == 0
