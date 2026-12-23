from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph

from ._utils import nbunch_keys, networkx_errors
from .exception import NetworkXError

__all__ = ["overall_reciprocity", "reciprocity"]


def reciprocity(G, nodes=None):
    if nodes is None:
        return overall_reciprocity(G)
    G = to_directed_graph(G)
    keys = nbunch_keys(G, nodes)
    found = G.vector_to_dict(algorithms.reciprocity(G, mask=G.list_to_mask(keys)))
    if nodes not in G:
        return {node: found.get(node) for node in keys}  # as in NetworkX, None without edges
    if nodes not in found:
        raise NetworkXError("Not defined for isolated nodes.")
    return found[nodes]


@networkx_errors()
def overall_reciprocity(G):
    G = to_graph(G)
    if not G.is_directed() and G._A.nvals:
        return 0.0  # no edge has a second one back, as NetworkX counts them
    return algorithms.overall_reciprocity(G)
