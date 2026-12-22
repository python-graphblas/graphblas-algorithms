import numbers

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .exception import NetworkXError

__all__ = ["number_of_walks"]


def number_of_walks(G, walk_length):
    if walk_length < 0:
        raise ValueError(f"`walk_length` cannot be negative: {walk_length}")
    G = to_graph(G)
    if len(G) == 0:
        raise NetworkXError("Graph has no nodes or edges")
    if not isinstance(walk_length, numbers.Integral):
        raise ValueError("exponent must be an integer")  # noqa: TRY004 (as NetworkX does)
    return G.matrix_to_nodenodemap(algorithms.number_of_walks(G, walk_length), fill_value=0)
