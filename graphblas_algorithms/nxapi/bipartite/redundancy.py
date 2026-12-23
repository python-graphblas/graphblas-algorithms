from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ..exception import NetworkXError

__all__ = ["node_redundancy"]


def node_redundancy(G, nodes=None):
    G = to_graph(G)
    nodes = list(G if nodes is None else nodes)
    result = algorithms.bipartite.node_redundancy(G, nodes)
    if result.nvals < len(set(nodes)):
        raise NetworkXError(
            "Cannot compute redundancy coefficient for a node that has fewer than two neighbors."
        )
    return G.vector_to_dict(result, nodes=nodes)
