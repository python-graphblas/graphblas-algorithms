from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run

__all__ = [
    "fast_could_be_isomorphic",
    "faster_could_be_isomorphic",
]


def _undirected_only(bound):
    # NetworkX counts triangles, and refuses a directed graph with NetworkXNotImplemented; but
    # a call whose graphs differ in order or degrees is answered False before that.
    if bound["G1"].is_directed() or bound["G2"].is_directed():
        return "fast_could_be_isomorphic is not implemented for directed graphs; networkx serves it"
    return None


@can_run(_undirected_only)
def fast_could_be_isomorphic(G1, G2):
    G1 = to_graph(G1)
    G2 = to_graph(G2)
    return algorithms.fast_could_be_isomorphic(G1, G2)


def faster_could_be_isomorphic(G1, G2):
    G1 = to_graph(G1)
    G2 = to_graph(G2)
    return algorithms.faster_could_be_isomorphic(G1, G2)
