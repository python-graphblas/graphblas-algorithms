from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

__all__ = ["voterank"]


def voterank(G, number_of_nodes=None):
    G = to_graph(G)
    chosen = algorithms.voterank(G, number_of_nodes)
    return G.list_to_keys(chosen.to_dense())
