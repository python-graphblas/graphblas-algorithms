from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import only_degrees, should_run

__all__ = ["degree_centrality", "in_degree_centrality", "out_degree_centrality"]


@should_run(only_degrees)
def degree_centrality(G):
    G = to_graph(G)
    result = algorithms.degree_centrality(G)
    return G.vector_to_nodemap(result, fill_value=0.0)


@should_run(only_degrees)
@not_implemented_for("undirected")
def in_degree_centrality(G):
    G = to_directed_graph(G)
    result = algorithms.in_degree_centrality(G)
    return G.vector_to_nodemap(result, fill_value=0.0)


@should_run(only_degrees)
@not_implemented_for("undirected")
def out_degree_centrality(G):
    G = to_directed_graph(G)
    result = algorithms.out_degree_centrality(G)
    return G.vector_to_nodemap(result, fill_value=0.0)
