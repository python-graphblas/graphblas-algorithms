from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import networkx_errors

__all__ = ["gutman_index", "hyper_wiener_index", "schultz_index", "wiener_index"]


@networkx_errors(dijkstra=True)
def wiener_index(G, weight=None):
    G = to_graph(G, weight=weight)
    return algorithms.wiener_index(G, weighted=True)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@networkx_errors(dijkstra=True)
def schultz_index(G, weight=None):
    G = to_graph(G, weight=weight)
    return algorithms.schultz_index(G, weighted=True)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@networkx_errors(dijkstra=True)
def gutman_index(G, weight=None):
    G = to_graph(G, weight=weight)
    return algorithms.gutman_index(G, weighted=True)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@networkx_errors(dijkstra=True)
def hyper_wiener_index(G, weight=None):
    G = to_graph(G, weight=weight)
    return algorithms.hyper_wiener_index(G, weighted=True)
