from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import networkx_errors
from .distance_measures import diameter  # noqa: F401 (NetworkX's module has it too)

__all__ = ["intersection_array", "is_distance_regular", "is_strongly_regular"]


@not_implemented_for("directed")
@networkx_errors()
def is_distance_regular(G):
    G = to_undirected_graph(G)
    return algorithms.is_distance_regular(G)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@networkx_errors()
def intersection_array(G):
    G = to_undirected_graph(G)
    return algorithms.intersection_array(G)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@networkx_errors()
def is_strongly_regular(G):
    G = to_undirected_graph(G)
    return algorithms.is_strongly_regular(G)
