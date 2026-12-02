from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._utils import converted_from
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run
from ..exception import NetworkXError, NetworkXException

# is_cover and is_partition are found here too, as in NetworkX
from .community_utils import (  # noqa: F401
    _is_partition,
    _memberships,
    _read_memberships,
    is_cover,
    is_partition,
)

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


def _as_networkx_shows(G):
    """`str` of the NetworkX graph `G` was converted from, which NetworkX's messages show."""
    if (source := converted_from(G)) is not None:
        return str(source)  # its class, a subclass's own, and what that class counts as edges
    # Built here, or its graph is gone: shown as a stock graph with the same nodes and edges.
    kind = "DiGraph" if G.is_directed() else "Graph"
    named = f" named {G.name!r}" if G.name else ""
    edges = G._A.nvals
    if not G.is_directed():
        edges = (edges + G.get_property("diag").nvals) // 2
    return f"{kind}{named} with {len(G)} nodes and {edges} edges"


def _not_a_partition(G, communities):
    try:
        from networkx.algorithms.community.quality import NotAPartition
    except ImportError:  # pragma: no cover (import)
        return NetworkXError(
            f"{communities} is not a valid partition of the graph {_as_networkx_shows(G)}"
        )
    return NotAPartition(_as_networkx_shows(G), communities)


def modularity(G, communities, weight="weight", resolution=1):
    # `G` itself is kept: a NetworkX graph converted here is what the message shows
    graph = to_graph(G, weight=weight)
    if not isinstance(communities, list):
        communities = list(communities)
    S = _memberships(graph, communities)
    if not _is_partition(graph, communities, S):
        raise _not_a_partition(graph, communities)
    return algorithms.modularity(graph, S, resolution=resolution, weighted=weight is not None)


@not_implemented_for("directed")
def overlapping_modularity(G, communities, *, weight="weight", resolution=1):
    G = to_graph(G, weight=weight)
    if not isinstance(communities, list):
        communities = list(communities)
    S, plain = _read_memberships(G, communities)
    if not algorithms.is_cover(G, S):
        raise NetworkXError("`communities` is not a valid cover of the nodes of G")
    weighted = weight is not None
    if plain:
        return algorithms.overlapping_modularity(G, S, resolution=resolution, weighted=weighted)
    deg_sum = algorithms.community.quality._degree_sum(G, weighted)
    if deg_sum == 0:
        return 0.0  # as NetworkX answers, before its sum meets any member
    _raise_as_networkx_does(G, communities)
    # NetworkX read a block that is an iterator when it checked the cover, and its sum meets
    # that block empty: its members count toward the cover, and the block adds what an empty
    # community adds, computed as NetworkX computes it (0.0, or nan for an infinite resolution).
    kept = [i for i, community in enumerate(communities) if iter(community) is not community]
    empty = 2 * 0 / deg_sum - resolution * (0 / deg_sum) ** 2
    rest = sum(empty for _ in range(len(communities) - len(kept)))
    if not kept:
        return rest
    if len(kept) < len(communities):
        S = S[:, kept].new()
    return rest + algorithms.overlapping_modularity(G, S, resolution=resolution, weighted=weighted)


def _raise_as_networkx_does(G, communities):
    """Raise what NetworkX's sum over a cover meets: a member that is not a node, or unhashable.

    It takes the communities in order, each as a set, and looks each member up in the degrees:
    TypeError for an unhashable member, KeyError for one `G` does not have. A block that is an
    iterator was read when the cover was checked, and is empty by then.
    """
    for community in communities:
        for node in set(community):
            if node not in G:
                raise KeyError(node)


def _not_an_iterator(bound):
    # NetworkX checks the partition before it dispatches, reading an iterator to its end.
    partition = bound.get("partition")
    if partition is not None and iter(partition) is partition:
        return (
            "partition_quality is handed an iterator that NetworkX has already read to check "
            "the partition; networkx serves it"
        )
    return None


@can_run(_not_an_iterator)
def partition_quality(G, partition):
    G = to_graph(G)
    if not isinstance(partition, list):
        partition = list(partition)
    S = _memberships(G, partition)
    if not _is_partition(G, partition, S):
        raise NetworkXError("`partition` is not a valid partition of the nodes of G")
    return algorithms.partition_quality(G, S)
