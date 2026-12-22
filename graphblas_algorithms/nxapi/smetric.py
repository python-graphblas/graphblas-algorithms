from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

__all__ = ["s_metric"]


def s_metric(G):
    G = to_graph(G)
    return algorithms.s_metric(G)
