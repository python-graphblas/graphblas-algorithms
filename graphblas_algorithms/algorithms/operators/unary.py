from graphblas import select

from .._helpers import as_graph
from ..exceptions import GraphBlasAlgorithmException

__all__ = ["complement", "reverse"]


def complement(G, *, name="complement"):
    """The graph with an edge between two nodes wherever `G` has none, without weights.

    It has no self-loops. If `G` is directed, each direction counts by itself. If `G` has few edges,
    this has almost `n**2`.
    """
    G = as_graph(G)
    A = G._A
    R = (~A.S).new(A.dtype, name=name)
    R << select.offdiag(R)
    # Edges the input did not have, so bare, as NetworkX's.
    return G._of(R, None, G._key_to_id)


def reverse(G, copy=True):
    """The directed graph with each edge the other way, and its weight.

    This is a new graph whatever `copy` is. Raises GraphBlasAlgorithmException if `G` is undirected.
    """
    G = as_graph(G)
    if not G.is_directed():
        raise GraphBlasAlgorithmException("Cannot reverse an undirected graph.")
    return G.reverse(copy=copy)
