from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import only_degrees, should_run
from ..exception import NetworkXNotImplemented

__all__ = [
    "fast_could_be_isomorphic",
    "faster_could_be_isomorphic",
]


def fast_could_be_isomorphic(G1, G2):
    G1 = to_graph(G1)
    G2 = to_graph(G2)
    if G1.is_directed() or G2.is_directed():
        # NetworkX compares the degrees before it counts triangles, which it does not for digraphs
        if not algorithms.faster_could_be_isomorphic(G1, G2):
            return False
        raise NetworkXNotImplemented("not implemented for directed type")
    return algorithms.fast_could_be_isomorphic(G1, G2)


@should_run(only_degrees)
def faster_could_be_isomorphic(G1, G2):
    G1 = to_graph(G1)
    G2 = to_graph(G2)
    return algorithms.faster_could_be_isomorphic(G1, G2)
