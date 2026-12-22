from graphblas import select

from ..exceptions import GraphBlasAlgorithmException

__all__ = ["complement", "reverse"]


def complement(G, *, name="complement"):
    """The graph with an edge between two nodes wherever `G` has none, without weights.

    It has no self-loops. If `G` is directed, each direction counts by itself. If `G` has few edges,
    this has almost `n**2`.
    """
    A = G._A
    R = (~A.S).new(A.dtype, name=name)
    R << select.offdiag(R)
    # Edges the input did not have, so bare, as NetworkX's.
    return type(G)(R, key_to_id=G._key_to_id, weight=None)


def reverse(G, copy=True):
    """The directed graph with each edge the other way, and its weight.

    This is a new graph whatever `copy` is. Raises GraphBlasAlgorithmException if `G` is undirected.
    """
    if not G.is_directed():
        raise GraphBlasAlgorithmException("Cannot reverse an undirected graph.")
    return G.reverse(copy=copy)
