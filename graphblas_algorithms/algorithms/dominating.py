from graphblas.semiring import any_pair

from ._helpers import as_graph, as_set, as_undirected_graph
from .components._labels import component_labels
from .exceptions import PointlessConcept

__all__ = ["is_connected_dominating_set", "is_dominating_set"]


def is_dominating_set(G, S):
    """Whether every node is in a set or has an edge from a node in it.

    A set is a Vector with an entry for each of its nodes; in a BOOL Vector, False means not in the
    set. In a directed graph, an edge to a node in the set does not help.
    """
    G = as_graph(G)
    S = as_set(S)
    nbrs = any_pair[bool](S @ G._A).new(mask=~S.S)
    return nbrs.size - S.nvals - nbrs.nvals == 0


def is_connected_dominating_set(G, S):
    """Whether a set dominates an undirected graph and the edges within it connect it.

    Sets are as in `is_dominating_set`. Raises PointlessConcept for the empty set of a graph
    without nodes, which dominates it but has no connectivity.
    """
    G, S = as_undirected_graph(G, values=False), as_set(S)
    if not is_dominating_set(G, S):
        return False
    ids = S.to_coo(values=False)[0]
    if len(ids) == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    labels = component_labels(G._A[ids, ids].new())
    return bool((labels == labels[0]).all())
