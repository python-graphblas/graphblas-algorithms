from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import nbunch_keys

__all__ = ["is_isolate", "isolates", "number_of_isolates"]


def is_isolate(G, n):
    G = to_graph(G)
    if n in G:
        return algorithms.is_isolate(G, n)
    # NetworkX's `G.degree(n) == 0` reads anything else as an nbunch: a degree view, never 0,
    # once its members pass the nbunch rules.
    nbunch_keys(G, n)
    return False


def isolates(G):
    G = to_graph(G)
    result = algorithms.isolates(G)
    # NetworkX returns a generator, so `next(isolates(G))` works; a NodeSet is only iterable.
    return iter(G.vector_to_nodeset(result))


def number_of_isolates(G):
    G = to_graph(G)
    return algorithms.number_of_isolates(G)
