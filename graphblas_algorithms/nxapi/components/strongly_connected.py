from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.utils import not_implemented_for

from ..exception import NetworkXPointlessConcept

# `strongly_connected_components` and `condensation` are left to NetworkX. Its components come
# in the order of a depth-first walk that follows the order each node's edges were added, which
# a matrix does not keep, and NetworkX's own tests read that order (the condensation's node
# numbers follow it). A condensation's `members` node attribute has no place in a backend graph.
__all__ = ["is_strongly_connected", "number_strongly_connected_components"]


@not_implemented_for("undirected")
def is_strongly_connected(G):
    G = to_directed_graph(G)
    try:
        return algorithms.is_strongly_connected(G)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


@not_implemented_for("undirected")
def number_strongly_connected_components(G):
    G = to_directed_graph(G)
    return algorithms.number_strongly_connected_components(G)
