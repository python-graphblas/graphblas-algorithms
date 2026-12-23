from graphblas import select

from .._chunks import check_memory
from .._helpers import as_graph
from ..exceptions import GraphBlasAlgorithmException

__all__ = ["complement", "reverse"]


def complement(G):
    """The graph with an edge between two nodes wherever `G` has none, without weights.

    It has no self-loops. If `G` is directed, each direction counts by itself. If `G` has few edges,
    this has almost `n**2`, and is for small graphs. If it cannot fit in memory, this raises
    MemoryError before it begins.
    """
    G = as_graph(G)
    n = len(G)
    check_memory("complement", n, n * n - G._A.nvals)
    R = (~G._A.S).new(int, name="complement")
    R << select.offdiag(R)
    # Edges the input did not have, so bare, as NetworkX's.
    return G._of(R, None, G._key_to_id)


def reverse(G):
    """The directed graph with each edge the other way, and its weight.

    Raises GraphBlasAlgorithmException if `G` is undirected.
    """
    G = as_graph(G)
    if not G.is_directed():
        raise GraphBlasAlgorithmException("Cannot reverse an undirected graph.")
    return G.reverse()
