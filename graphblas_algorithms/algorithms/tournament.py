import numpy as np
from graphblas import binary, select

from ._helpers import as_graph, checked_sum_type

__all__ = ["is_tournament", "score_sequence", "tournament_matrix"]


def is_tournament(G):
    """Whether every two nodes of a directed graph are joined by exactly one edge.

    No node may have an edge to itself.
    """
    G = as_graph(G)
    A = G._A
    if A.nvals != A.nrows * (A.ncols - 1) // 2 or G.get_property("has_self_edges"):
        return False
    return select.triu(A.T, 1).new(mask=A.S).nvals == 0


def score_sequence(G):
    """Each node's number of outgoing edges, sorted from the least: in a tournament, its wins.

    An integer NumPy array, not a Vector, as the places in it are not those of the nodes.
    """
    return np.sort(as_graph(G).get_property("row_degrees+").to_dense(0))


def tournament_matrix(G):
    """Each edge's weight less that of the edge the other way, a missing edge counting as 0.

    Raises OverflowError if an integer weight is 2**62 or more in size.
    """
    G = as_graph(G)
    A = G._A
    minus = binary.minus[checked_sum_type(G, "pair")]
    return A.ewise_union(A.T, minus, 0, 0).new(name="tournament_matrix")
