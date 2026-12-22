from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph

from .._utils import can_run
from ..exception import NetworkXError
from .cluster import _undirected_only

__all__ = ["node_redundancy"]


@can_run(_undirected_only)
def node_redundancy(G, nodes=None):
    G = to_undirected_graph(G)
    nodes = list(G if nodes is None else nodes)
    ids = [G._key_to_id[node] for node in nodes]
    result = algorithms.bipartite.node_redundancy(G, ids)
    if result.nvals < len(set(ids)):
        raise NetworkXError(
            "Cannot compute redundancy coefficient for a node that has fewer than two neighbors."
        )
    return dict(zip(nodes, result.to_dense(0)[ids].tolist(), strict=True))
