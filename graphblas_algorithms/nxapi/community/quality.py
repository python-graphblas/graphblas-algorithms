from itertools import chain

from graphblas import Vector, monoid

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import not_implemented_for
from ..exception import NetworkXError, NetworkXException

# is_cover and is_partition are found here too, as in NetworkX
from .community_utils import _is_partition, _memberships, is_cover, is_partition  # noqa: F401

__all__ = ["modularity", "overlapping_modularity", "partition_quality"]


def intra_community_edges(G, partition):
    G = to_graph(G)
    return algorithms.intra_community_edges(G, _memberships(G, list(partition)))


def inter_community_edges(G, partition):
    G = to_graph(G)
    partition = list(partition.values() if isinstance(partition, dict) else partition)
    S = _memberships(G, partition)
    # As in NetworkX, some nodes may be in no block, but none in two, and no block may name a
    # node the graph does not have
    if sum(map(len, partition)) != S.reduce_rowwise(monoid.any).new().nvals:
        raise NetworkXException("each node must be in exactly one part of `partition`")
    return algorithms.inter_community_edges(G, S)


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
    return algorithms.modularity.unchecked(G, S, resolution=resolution, weighted=weight is not None)


@not_implemented_for("directed")
def overlapping_modularity(G, communities, *, weight="weight", resolution=1):
    G = to_graph(G, weight=weight)
    if not isinstance(communities, list):
        communities = list(communities)
    S = _memberships(G, communities)
    if not algorithms.is_cover(G, S):
        raise NetworkXError("`communities` is not a valid cover of the nodes of G")
    weighted = weight is not None
    absent = S.reduce_scalar(monoid.plus).get(0) < sum(map(len, communities))
    every_node = Vector.from_scalar(True, len(G))
    if absent and algorithms.volume(G, every_node, weighted=weighted) != 0:
        # A cover may name nodes that G does not have, but NetworkX looks up their degrees unless
        # the degrees add up to 0
        raise KeyError(next(n for n in chain.from_iterable(communities) if n not in G))
    return algorithms.overlapping_modularity.unchecked(
        G, S, resolution=resolution, weighted=weighted
    )


def partition_quality(G, partition):
    G = to_graph(G)
    if not isinstance(partition, list):
        partition = list(partition)
    S = _memberships(G, partition)
    if not _is_partition(G, partition, S):
        raise NetworkXError("`partition` is not a valid partition of the nodes of G")
    return tuple(algorithms.partition_quality(G, S))
