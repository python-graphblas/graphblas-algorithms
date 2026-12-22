from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

__all__ = ["number_of_selfloops"]


def number_of_selfloops(G):
    G = to_graph(G)
    return algorithms.number_of_selfloops(G)
