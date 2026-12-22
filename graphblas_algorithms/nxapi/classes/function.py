from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import should_run

__all__ = ["number_of_selfloops"]


@should_run(lambda bound: "NetworkX finds the self-loops with one lookup per node")
def number_of_selfloops(G):
    G = to_graph(G)
    return algorithms.number_of_selfloops(G)
