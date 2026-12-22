from graphblas import monoid

from ._helpers import as_graph, as_undirected_graph, undirected_degrees
from .exceptions import PointlessConcept

__all__ = ["is_k_regular", "is_regular"]


def is_regular(G):
    """Whether all nodes have the same number of edges; if directed, of edges in and of edges out.

    A self-loop of an undirected graph counts twice. Raises PointlessConcept if there are no nodes.
    """
    G = as_graph(G)
    if len(G) == 0:
        raise PointlessConcept("Graph has no nodes.")
    if G._A.nvals == 0:
        return True  # every node has degree 0
    # The graph has edges, so it is not regular if any node has no entry (degree 0)
    if not G.is_directed():
        degrees = undirected_degrees(G)
        if degrees.nvals != degrees.size:
            return False
        d = degrees.get(0)
        return (degrees == d).reduce(monoid.land).get(True)
    row_degrees = G.get_property("row_degrees+")
    if row_degrees.nvals != row_degrees.size:
        return False
    column_degrees = G.get_property("column_degrees+")
    if column_degrees.nvals != column_degrees.size:
        return False
    d = row_degrees.get(0)
    if not (row_degrees == d).reduce(monoid.land):
        return False
    d = column_degrees.get(0)
    return (column_degrees == d).reduce(monoid.land).get(True)


def is_k_regular(G, k):
    """Whether every node of an undirected graph has `k` edges, a self-loop counting twice.

    True for any `k` if there are no nodes.
    """
    G = as_undirected_graph(G)
    degrees = undirected_degrees(G)
    if degrees.nvals != degrees.size:
        return k == 0 and degrees.nvals == 0  # a node with no entry has degree 0
    # the null graph reduces over nothing: True, as NetworkX answers
    return (degrees == k).reduce(monoid.land).get(True)
