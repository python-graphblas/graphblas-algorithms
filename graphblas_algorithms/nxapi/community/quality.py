from collections.abc import Iterator

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run
from ..exception import NetworkXError, NetworkXException

# is_cover and is_partition are found here too, as in NetworkX
from .community_utils import _is_partition, _memberships, is_cover, is_partition  # noqa: F401

__all__ = ["modularity", "overlapping_modularity", "partition_quality"]


def intra_community_edges(G, partition):
    G = to_graph(G)
    partition = [G.set_to_vector(block, ignore_extra=True) for block in partition]
    return algorithms.intra_community_edges(G, partition)


def _blocks_as_read(bound):
    """Leave to NetworkX a `partition` that its `quotient_graph` reads as no list of blocks.

    A function is an equivalence relation, whose classes NetworkX finds. An iterator is read
    twice there, once to find the nodes and once to check them, so the second reading finds
    it empty, and NetworkX raises for nearly any graph.
    """
    partition = bound["partition"]
    if callable(partition):
        return "A `partition` given as a relation is left to NetworkX; networkx serves it"
    if isinstance(partition, Iterator):
        return "NetworkX reads `partition` twice, and an iterator once; networkx serves it"
    return None


def _blocks(G, partition):
    """The blocks of `partition`, as NetworkX's `quotient_graph` reads them.

    A dict's blocks are its values. NetworkX counts on the graph restricted to the union of
    the blocks, which must then be split exactly: no node twice, and none the graph does not
    have. Its check is followed step by step, as it reads each block twice and takes the
    blocks' lengths last, so a block that is a generator fails where it fails there.
    """
    if isinstance(partition, dict):
        partition = partition.values()
    partition = list(partition)
    covered = set().union(*partition)
    size = len(G) if len(covered) == len(G) else sum(node in G for node in covered)
    named = {node for block in partition for node in block if node in G}
    if not size == len(named) == sum(len(block) for block in partition):
        raise NetworkXException("each node must be in exactly one part of `partition`")
    return partition


@can_run(_blocks_as_read)
def inter_community_edges(G, partition):
    G = to_graph(G)
    partition = [G.set_to_vector(block) for block in _blocks(G, partition)]
    return algorithms.inter_community_edges(G, partition)


@can_run(_blocks_as_read)
def inter_community_non_edges(G, partition):
    G = to_graph(G)
    return algorithms.inter_community_non_edges(G, _memberships(G, _blocks(G, partition)))


def _not_a_partition(G, communities):
    try:
        from networkx.algorithms.community.quality import NotAPartition
    except ImportError:  # pragma: no cover (import)
        return NetworkXError(f"{communities} is not a valid partition of the graph {G}")
    return NotAPartition(G, communities)


def modularity(G, communities, weight="weight", resolution=1):
    G = to_graph(G, weight=weight)
    if not isinstance(communities, list):
        communities = list(communities)
    S = _memberships(G, communities)
    if not _is_partition(G, communities, S):
        raise _not_a_partition(G, communities)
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
