from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ..exception import NetworkXException

__all__ = []


def intra_community_edges(G, partition):
    G = to_graph(G)
    partition = [G.set_to_vector(block, ignore_extra=True) for block in partition]
    return algorithms.intra_community_edges(G, partition)


def inter_community_edges(G, partition):
    G = to_graph(G)
    # NetworkX counts on the graph restricted to the union of the blocks, which must then be
    # split exactly: no node twice, and none the graph does not have
    partition = list(partition)
    covered = set().union(*partition)
    if sum(len(block) for block in partition) != len(covered) or any(
        node not in G for node in covered
    ):
        raise NetworkXException("each node must be in exactly one part of `partition`")
    partition = [G.set_to_vector(block) for block in partition]
    return algorithms.inter_community_edges(G, partition)
