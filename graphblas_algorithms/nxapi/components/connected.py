from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import few_nodes, networkx_errors, should_run

__all__ = [
    "connected_components",
    "is_connected",
    "node_connected_component",
    "number_connected_components",
]


@should_run(few_nodes)
@not_implemented_for("directed")
@networkx_errors()
def is_connected(G):
    G = to_undirected_graph(G)
    return algorithms.is_connected(G)


@should_run(few_nodes)
@not_implemented_for("directed")
def node_connected_component(G, n):
    G = to_undirected_graph(G)
    rv = algorithms.node_connected_component(G, n)
    return G.vector_to_set(rv)


@should_run(few_nodes)
@not_implemented_for("directed")
def connected_components(G):
    G = to_undirected_graph(G)
    yield from algorithms.connected_components(G)


@should_run(few_nodes)
@not_implemented_for("directed")
def number_connected_components(G):
    G = to_undirected_graph(G)
    return algorithms.number_connected_components(G)
