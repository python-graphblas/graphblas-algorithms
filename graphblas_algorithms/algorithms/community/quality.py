from graphblas import Vector
from graphblas.semiring import plus_pair

__all__ = ["inter_community_edges", "intra_community_edges"]


def intra_community_edges(G, partition):
    A = G._A
    count = 0
    for block in partition:
        count += plus_pair(A @ block).new(mask=block.S).reduce().get(0)
    if not G.is_directed():
        # an undirected edge is stored twice and a self-loop once, so count the loops again
        diag = G.get_property("diag")
        count += sum(diag.dup(mask=block.S).nvals for block in partition)
        count //= 2
    return count


def inter_community_edges(G, partition):
    A = G._A
    count = 0
    # an edge to a node no block holds is not counted
    covered = Vector(bool, size=A.nrows)
    for block in partition:
        covered(block.S) << True
    for block in partition:
        outside = covered.dup(mask=~block.S)
        count += plus_pair(A @ block).new(mask=outside.S).reduce().get(0)
    if not G.is_directed():
        count //= 2  # once from each end's block
    return count
