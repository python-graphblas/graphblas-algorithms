import numpy as np
from graphblas.semiring import any_pair

from ._helpers import as_graph, as_set, as_undirected_graph
from .components._labels import weak_component_labels
from .exceptions import PointlessConcept
from .independent_set import _degree_steps, _first_independent_set, _turns

__all__ = ["dominating_set", "is_connected_dominating_set", "is_dominating_set"]


def dominating_set(G, nodes=(), *, seed=None):
    """A set of nodes such that every other node has an edge from one of them.

    It is small, as nodes with many edges are taken first, but there may be smaller ones.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Weights are ignored.
    nodes : list of labels or Vector, optional
        Nodes that the set must have.
    seed : int or numpy.random.Generator, optional
        The same seed gives the same set.

    Returns
    -------
    Vector
        True at the nodes of the set, with no entry elsewhere.
    """
    G = as_graph(G)
    degrees = G.get_property("row_degrees+").to_dense(0)
    turn = _turns(np.random.default_rng(seed).random(len(G)) - _degree_steps(degrees + 1))
    given = G.list_to_vector(nodes)
    reached = any_pair[bool](given @ G._A).new()
    turn = turn.dup(mask=~(given | reached).new().S)
    AT = G.get_property("AT") if G.is_directed() else G._A  # no value is read: a bitmap is good
    chosen = _first_independent_set(AT, turn, "dominating_set")
    chosen(given.S) << True
    return chosen


def is_dominating_set(G, S):
    """Whether every node is in a set or has an edge from a node in it.

    A set is a Vector with an entry for each of its nodes; in a BOOL Vector, False means not in the
    set. In a directed graph, an edge to a node in the set does not help.
    """
    G = as_graph(G)
    S = as_set(G, S)
    nbrs = any_pair[bool](S @ G._A).new(mask=~S.S)
    return nbrs.size - S.nvals - nbrs.nvals == 0


def is_connected_dominating_set(G, S):
    """Whether a set dominates an undirected graph and the edges within it connect it.

    Sets are as in `is_dominating_set`. Raises PointlessConcept for the empty set of a graph
    without nodes, which dominates it but has no connectivity.
    """
    G = as_undirected_graph(G)
    S = as_set(G, S)
    if not is_dominating_set(G, S):
        return False
    ids = S.to_coo(values=False)[0]
    if len(ids) == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    labels = weak_component_labels(G._A[ids, ids].new())
    return bool((labels == labels[0]).all())
