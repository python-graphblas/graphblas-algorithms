from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph

from .._utils import few_nodes, networkx_errors, should_run

__all__ = [
    "is_weakly_connected",
    "number_weakly_connected_components",
    "weakly_connected_components",
]


@should_run(few_nodes)
@networkx_errors()
def is_weakly_connected(G):
    G = to_directed_graph(G)
    return algorithms.is_weakly_connected(G)


@should_run(few_nodes)
def weakly_connected_components(G):
    G = to_directed_graph(G)
    yield from algorithms.weakly_connected_components(G)


@should_run(few_nodes)
def number_weakly_connected_components(G):
    G = to_directed_graph(G)
    return algorithms.number_weakly_connected_components(G)
