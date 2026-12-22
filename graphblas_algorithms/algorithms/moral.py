from graphblas import binary, select
from graphblas.semiring import any_pair

from graphblas_algorithms.classes import Graph

from ._helpers import as_directed_graph

__all__ = ["moral_graph"]


def moral_graph(G):
    """A directed graph without its directions, and with an edge between nodes that share a child.

    An edge keeps its weight, and one added between two parents has a weight of 1. Where edges
    go both ways between two nodes, the weight is that of the edge from the later one.
    """
    G = as_directed_graph(G)
    A = G._A
    AT = G.get_property("AT")
    # The lower triangle, where each entry of `A` is an edge from the later of its nodes.
    lower = binary.first(select.tril(A) | select.tril(AT)).new()
    parents = select.tril(any_pair[bool](A @ AT), -1).new()
    lower(~lower.S) << parents.apply(binary.pair, right=1).new(lower.dtype)
    M = binary.first(lower | lower.T).new(name="moral_graph")
    rv = Graph._of(M, G._weight, G._key_to_id)
    rv.graph.update(G.graph)
    rv._node_attrs = G._copied_node_attrs()
    return rv
