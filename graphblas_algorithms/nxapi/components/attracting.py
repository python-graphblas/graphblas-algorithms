from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.utils import not_implemented_for

__all__ = ["attracting_components", "is_attracting_component", "number_attracting_components"]


@not_implemented_for("undirected")
def attracting_components(G):
    G = to_directed_graph(G)
    yield from algorithms.attracting_components(G)


@not_implemented_for("undirected")
def number_attracting_components(G):
    G = to_directed_graph(G)
    return algorithms.number_attracting_components(G)


@not_implemented_for("undirected")
def is_attracting_component(G):
    G = to_directed_graph(G)
    return algorithms.is_attracting_component(G)
