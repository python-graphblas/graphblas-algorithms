from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph

from .._utils import networkx_errors, not_implemented_for

__all__ = ["is_semiconnected"]


@not_implemented_for("undirected")
@networkx_errors()
def is_semiconnected(G):
    G = to_directed_graph(G)
    return algorithms.is_semiconnected(G)
