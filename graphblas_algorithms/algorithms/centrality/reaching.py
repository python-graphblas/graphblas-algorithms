import numpy as np

from .._helpers import as_graph
from ..exceptions import PointlessConcept
from ..shortest_paths._hop_counts import hop_counts
from ..shortest_paths._lengths import reverse

__all__ = ["global_reaching_centrality", "local_reaching_centrality"]


def _check_size(G):
    if len(G) < 2:
        raise PointlessConcept("Reaching centrality needs at least two nodes.")


def global_reaching_centrality(G):
    """The mean, over the nodes but one, of how far each local value falls short of the greatest.

    The local values are those of `local_reaching_centrality`. Raises PointlessConcept if there are
    fewer than two nodes.

    A Matrix is read as directed. For a symmetric one pass `Graph(A)`, or the result differs.

    This is for small graphs, as it searches from every node.
    """
    G = as_graph(G)
    _check_size(G)
    local = np.zeros(len(G))
    for d, where, counts in hop_counts(reverse(G)):
        local[where] += counts if G.is_directed() else counts / d
    return float((local.max() - local).sum()) / (len(G) - 1) / (len(G) - 1)


def local_reaching_centrality(G, node):
    """The share of the other nodes that `node` reaches, in a directed graph.

    In an undirected graph, the sum of `1 / d` over the lengths `d` from `node` to the nodes it
    reaches, over the number of other nodes. The lengths count edges; weights are not used. Raises
    PointlessConcept if there are no other nodes.

    A Matrix is read as directed. For a symmetric one pass `Graph(A)`, or the result differs.
    """
    G = as_graph(G)
    source = np.array([G._key_to_id[node]], np.uint64)
    _check_size(G)
    reached = (
        (counts / (1 if G.is_directed() else d)).sum() for d, _, counts in hop_counts(G, source)
    )
    return float(sum(reached)) / (len(G) - 1)
