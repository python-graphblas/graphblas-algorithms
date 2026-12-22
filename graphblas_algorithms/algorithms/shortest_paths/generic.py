from graphblas import monoid

from .._bfs import _bfs_plain
from ..exceptions import NoPath, PointlessConcept
from ._distance_batches import distance_batches
from ._hop_counts import equal_weight, total_hops
from .unweighted import bidirectional_shortest_path_length

__all__ = ["average_shortest_path_length", "has_path"]


def has_path(G, source, target):
    try:
        bidirectional_shortest_path_length(G, source, target)
    except NoPath:
        return False
    return True


def average_shortest_path_length(G):
    """The mean length over ordered pairs of distinct nodes; 0 for one node.

    Raises NoPath, before any length is found, unless every node reaches every node.
    """
    n = len(G)
    if n == 0:
        raise PointlessConcept(
            "the null graph has no paths, thus there is no average shortest path length"
        )
    if n == 1:
        return 0
    # Every node reaches every node when one node reaches all and all reach it.
    source = next(iter(G))
    directions = (False, True) if G.is_directed() else (False,)
    if any(_bfs_plain(G, source, transpose=t).nvals < n for t in directions):
        raise NoPath("Graph is not connected.")
    if (weight := equal_weight(G)) is not None:
        return total_hops(G) * weight / (n * (n - 1))
    # Lengths in floats, as the mean is: integer lengths, and their sum, can pass 2**63.
    batches = distance_batches(G, dtype=float)
    total = sum(D.reduce_scalar(monoid.plus).get(0) for _ids, D in batches)
    return total / (n * (n - 1))
