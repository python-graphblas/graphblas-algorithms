from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph

from .exception import NetworkXError, NetworkXPointlessConcept

__all__ = ["ancestors", "descendants", "is_aperiodic"]


def descendants(G, source):
    G = to_graph(G)
    try:
        result = algorithms.descendants(G, source)
    except KeyError as e:
        raise NetworkXError(*e.args) from e
    else:
        return G.vector_to_nodeset(result)


def ancestors(G, source):
    G = to_graph(G)
    try:
        result = algorithms.ancestors(G, source)
    except KeyError as e:
        raise NetworkXError(*e.args) from e
    else:
        return G.vector_to_nodeset(result)


def is_aperiodic(G):
    if not G.is_directed():
        # NetworkX 3.6.1's words. Later versions refuse an undirected graph before dispatching.
        raise NetworkXError("is_aperiodic not defined for undirected graphs")
    G = to_directed_graph(G)
    if len(G) == 0:
        raise NetworkXPointlessConcept("Graph has no nodes.")
    if not algorithms.is_strongly_connected(G):
        raise NetworkXError("Graph is not strongly connected.")
    return algorithms.is_aperiodic(G)
