from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph

from .._utils import networkx_errors

__all__ = ["is_semiconnected"]


@networkx_errors()
def is_semiconnected(G):
    G = to_directed_graph(G)
    return algorithms.is_semiconnected(G)
