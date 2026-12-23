from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import EmptyGraphError
from graphblas_algorithms.classes.digraph import to_graph

from .exception import NetworkXError

__all__ = ["flow_hierarchy"]


def flow_hierarchy(G, weight=None):
    G = to_graph(G, weight=weight)
    if not G.is_directed():
        raise NetworkXError("G must be a digraph in flow_hierarchy")
    try:
        return algorithms.flow_hierarchy.unchecked(G, weighted=True)
    except EmptyGraphError as e:
        raise NetworkXError(*e.args) from e
