from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph

from .._utils import networkx_errors, not_implemented_for, often_stops_early, should_run

__all__ = ["is_arborescence", "is_branching", "is_forest", "is_tree"]


@should_run(often_stops_early)
@not_implemented_for("undirected")
@networkx_errors()
def is_arborescence(G):
    return algorithms.is_arborescence(to_directed_graph(G))


@not_implemented_for("undirected")
@networkx_errors()
def is_branching(G):
    return algorithms.is_branching(to_directed_graph(G))


@networkx_errors()
def is_forest(G):
    return algorithms.is_forest(to_graph(G))


@should_run(often_stops_early)
@networkx_errors()
def is_tree(G):
    return algorithms.is_tree(to_graph(G))
