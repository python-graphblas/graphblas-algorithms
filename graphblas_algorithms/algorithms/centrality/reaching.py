import numpy as np

from ..shortest_paths._distance_batches import reverse
from ..shortest_paths._hop_counts import hop_counts

__all__ = ["global_reaching_centrality", "local_reaching_centrality"]


def global_reaching_centrality(G):
    """The mean, over the nodes but one, of how far each local value falls short of the greatest.

    The local values are those of `local_reaching_centrality`. The graph has at least two nodes.
    """
    local = np.zeros(len(G))
    for d, where, counts in hop_counts(reverse(G)):
        local[where] += counts if G.is_directed() else counts / d
    return float((local.max() - local).sum()) / (len(G) - 1) / (len(G) - 1)


def local_reaching_centrality(G, v):
    """The share of the other nodes that `v` reaches, in a directed graph.

    In an undirected graph, the sum of `1 / d` over the lengths `d` from `v` to the nodes it
    reaches, over the number of other nodes. The graph has at least two nodes.
    """
    source = np.array([G._key_to_id[v]], np.uint64)
    reached = (
        (counts / (1 if G.is_directed() else d)).sum() for d, _, counts in hop_counts(G, source)
    )
    return float(sum(reached)) / (len(G) - 1)
