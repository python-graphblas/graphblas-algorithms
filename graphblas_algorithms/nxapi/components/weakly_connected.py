from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import few_nodes, should_run
from ..exception import NetworkXPointlessConcept

__all__ = [
    "is_weakly_connected",
    "number_weakly_connected_components",
    "weakly_connected_components",
]


@should_run(few_nodes)
@not_implemented_for("undirected")
def is_weakly_connected(G):
    G = to_directed_graph(G)
    try:
        return algorithms.is_weakly_connected(G)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


@should_run(few_nodes)
@not_implemented_for("undirected")
def weakly_connected_components(G):
    G = to_directed_graph(G)
    yield from algorithms.weakly_connected_components(G)


@should_run(few_nodes)
@not_implemented_for("undirected")
def number_weakly_connected_components(G):
    G = to_directed_graph(G)
    return algorithms.number_weakly_connected_components(G)
