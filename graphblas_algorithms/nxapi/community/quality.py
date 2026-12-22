from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import not_implemented_for

from ..exception import NetworkXError, NetworkXException

# is_cover and is_partition are found here too, as in NetworkX
from .community_utils import _is_partition, _memberships, is_cover, is_partition  # noqa: F401

__all__ = ["modularity", "overlapping_modularity", "partition_quality"]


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


def inter_community_non_edges(G, partition):
    G = to_graph(G)
    partition = list(partition.values() if isinstance(partition, dict) else partition)
    edges = inter_community_edges(G, partition)
    sizes = [len(block) for block in partition]
    pairs = sum(sizes) ** 2 - sum(size**2 for size in sizes)
    if not G.is_directed():
        pairs //= 2
    return pairs - edges


def modularity(G, communities, weight="weight", resolution=1):
    G = to_graph(G, weight=weight)
    if not isinstance(communities, list):
        communities = list(communities)
    S = _memberships(G, communities)
    if not _is_partition(G, communities, S):
        from networkx.algorithms.community.quality import NotAPartition

        raise NotAPartition(G, communities)
    return algorithms.modularity(G, S, resolution=resolution, weighted=weight is not None)


@not_implemented_for("directed")
def overlapping_modularity(G, communities, *, weight="weight", resolution=1):
    G = to_graph(G, weight=weight)
    if not isinstance(communities, list):
        communities = list(communities)
    S = _memberships(G, communities)
    if not algorithms.is_cover(G, S):
        raise NetworkXError("`communities` is not a valid cover of the nodes of G")
    return algorithms.overlapping_modularity(
        G, S, resolution=resolution, weighted=weight is not None
    )


def partition_quality(G, partition):
    G = to_graph(G)
    if not isinstance(partition, list):
        partition = list(partition)
    S = _memberships(G, partition)
    if not _is_partition(G, partition, S):
        raise NetworkXError("`partition` is not a valid partition of the nodes of G")
    return algorithms.partition_quality(G, S)
