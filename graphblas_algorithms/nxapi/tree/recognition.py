from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import often_stops_early, should_run
from ..exception import NetworkXPointlessConcept

__all__ = ["is_arborescence", "is_branching", "is_forest", "is_tree"]


def _answer(kernel, G):
    try:
        return kernel(G)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


@should_run(often_stops_early)
@not_implemented_for("undirected")
def is_arborescence(G):
    return _answer(algorithms.is_arborescence, to_directed_graph(G))


@not_implemented_for("undirected")
def is_branching(G):
    return _answer(algorithms.is_branching, to_directed_graph(G))


def is_forest(G):
    return _answer(algorithms.is_forest, to_graph(G))


@should_run(often_stops_early)
def is_tree(G):
    return _answer(algorithms.is_tree, to_graph(G))
