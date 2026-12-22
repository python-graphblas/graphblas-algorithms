from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

__all__ = ["girth"]


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def girth(G):
    G = to_undirected_graph(G)
    return algorithms.girth(G)
