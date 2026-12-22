import numpy as np

from .._bfs import _bfs_level, _bfs_plain
from ..shortest_paths._hop_counts import hop_counts

__all__ = ["global_reaching_centrality", "local_reaching_centrality"]


def global_reaching_centrality(G):
    """The mean, over the nodes but one, of how far each local value falls short of the greatest.

    The local values are those of `local_reaching_centrality`. The graph has at least two nodes.
    """
    local = np.zeros(len(G))
    for d, where, counts in hop_counts(G, reverse=True):
        local[where] += counts if G.is_directed() else counts / d
    return float((local.max() - local).sum()) / (len(G) - 1) ** 2


def local_reaching_centrality(G, v):
    """The share of the other nodes that `v` reaches, in a directed graph.

    In an undirected graph, the sum of `1 / d` over the lengths `d` from `v` to the nodes it
    reaches, over the number of other nodes. The graph has at least two nodes.
    """
    if G.is_directed():
        return (_bfs_plain(G, v).nvals - 1) / (len(G) - 1)
    _, lengths = _bfs_level(G, v).to_coo()
    return float((1 / lengths[lengths > 0]).sum()) / (len(G) - 1)
