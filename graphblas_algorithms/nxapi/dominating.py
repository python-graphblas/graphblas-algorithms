from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .exception import NetworkXPointlessConcept

__all__ = ["is_connected_dominating_set", "is_dominating_set"]


@not_implemented_for("directed")
def is_connected_dominating_set(G, nbunch):
    G = to_undirected_graph(G)
    v = G.set_to_vector(nbunch, ignore_extra=True)
    try:
        return algorithms.is_connected_dominating_set(G, v)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


def is_dominating_set(G, nbunch):
    G = to_graph(G)
    v = G.set_to_vector(nbunch, ignore_extra=True)
    return algorithms.is_dominating_set(G, v)
