from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import nbunch_keys, only_degrees, should_run

__all__ = ["is_isolate", "isolates", "number_of_isolates"]


@should_run(only_degrees)
def is_isolate(G, n):
    G = to_graph(G)
    if n in G:
        return algorithms.is_isolate(G, n)
    # NetworkX's `G.degree(n) == 0` reads anything else as an nbunch: a degree view, never 0,
    # once its members pass the nbunch rules.
    nbunch_keys(G, n)
    return False


@should_run(only_degrees)
def isolates(G):
    G = to_graph(G)
    result = algorithms.isolates(G)
    return iter(G.vector_to_nodeset(result))  # NetworkX returns an iterator, for `next`


@should_run(only_degrees)
def number_of_isolates(G):
    G = to_graph(G)
    return algorithms.number_of_isolates(G)
