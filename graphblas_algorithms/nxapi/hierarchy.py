from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import networkx_errors
from .exception import NetworkXError

__all__ = ["flow_hierarchy"]


@networkx_errors()
def flow_hierarchy(G, weight=None):
    G = to_graph(G, weight=weight)
    if not G.is_directed():
        raise NetworkXError("G must be a digraph in flow_hierarchy")
    return algorithms.flow_hierarchy.unchecked(G, weighted=True)
