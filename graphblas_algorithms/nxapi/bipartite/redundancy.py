import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ..exception import NetworkXError

__all__ = ["node_redundancy"]


def node_redundancy(G, nodes=None):
    G = to_graph(G)
    nodes = list(G if nodes is None else nodes)
    ids = G.list_to_ids(nodes)
    result = algorithms.bipartite.node_redundancy(G, nodes)
    if result.nvals < np.unique(ids).size:
        raise NetworkXError(
            "Cannot compute redundancy coefficient for a node that has fewer than two neighbors."
        )
    return dict(zip(nodes, result.to_dense(0)[ids].tolist(), strict=True))
