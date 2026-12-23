from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

__all__ = ["voterank"]


def voterank(G, number_of_nodes=None):
    return algorithms.voterank(to_graph(G), number_of_nodes)
