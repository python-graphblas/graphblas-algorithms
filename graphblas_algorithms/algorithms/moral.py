from graphblas import Matrix, binary, select
from graphblas.semiring import any_pair

from graphblas_algorithms import Graph

__all__ = ["co_parents", "moral_graph"]


def co_parents(G):
    """The pairs of nodes that share a child and that `G` does not join, either way.

    A Matrix of the node ids, each pair once as `(i, j)` with `i < j`. A child's parents are
    its column of `A`, so `A @ A.T` pairs them; the mask leaves out the pairs `A` already
    joins, and a node's pair with itself.
    """
    A = G._A
    AT = G.get_property("AT")
    joined = Matrix(bool, A.nrows, A.ncols)
    joined(A.S) << True
    joined(AT.S) << True
    pairs = any_pair[bool](A @ AT).new(mask=~joined.S)
    return select.triu(pairs, 1).new()


def moral_graph(G):
    """`G` without directions, with each pair of nodes that share a child joined.

    An undirected graph of the structure alone: its values are all True, and name no attribute.
    """
    A = G._A
    pairs = co_parents(G)
    M = Matrix(bool, A.nrows, A.ncols)
    for edges in (A, G.get_property("AT"), pairs):
        M(edges.S) << True
    M(binary.any) << pairs.T
    return Graph(M, key_to_id=G._key_to_id, weight=None)
