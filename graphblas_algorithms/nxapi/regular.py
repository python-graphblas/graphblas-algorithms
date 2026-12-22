from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .exception import NetworkXPointlessConcept

__all__ = ["is_k_regular", "is_regular"]


def is_regular(G):
    G = to_graph(G)
    try:
        return algorithms.is_regular(G)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


@not_implemented_for("directed")
def is_k_regular(G, k):
    G = to_undirected_graph(G)
    return algorithms.is_k_regular(G, k)
