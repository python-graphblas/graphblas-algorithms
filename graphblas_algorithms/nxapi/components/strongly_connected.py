from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run
from ..exception import NetworkXPointlessConcept

__all__ = [
    "is_strongly_connected",
    "kosaraju_strongly_connected_components",
    "number_strongly_connected_components",
    "strongly_connected_components",
]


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


@not_implemented_for("undirected")
def strongly_connected_components(G):
    G = to_directed_graph(G)
    yield from algorithms.strongly_connected_components(G)


def _no_source(bound):
    # NetworkX 3.7 and earlier give sets that depend on the order of the walk.
    return None if bound["source"] is None else "`source` is not supported"


@can_run(_no_source)
@not_implemented_for("undirected")
def kosaraju_strongly_connected_components(G, source=None):
    if reason := _no_source({"source": source}):
        raise NotImplementedError(reason)
    G = to_directed_graph(G)
    yield from algorithms.strongly_connected_components(G)
