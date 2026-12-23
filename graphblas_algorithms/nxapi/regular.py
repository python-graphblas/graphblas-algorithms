from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph

from ._utils import networkx_errors, not_implemented_for, only_degrees, should_run

__all__ = ["is_k_regular", "is_regular"]


@should_run(only_degrees)
@networkx_errors()
def is_regular(G):
    G = to_graph(G)
    return algorithms.is_regular(G)


@should_run(only_degrees)
@not_implemented_for("directed")
def is_k_regular(G, k):
    G = to_undirected_graph(G)
    return algorithms.is_k_regular(G, k)
