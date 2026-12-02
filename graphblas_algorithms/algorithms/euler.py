"""Eulerian predicates: a test of the degrees, then, if it passes, one of connectivity.

NetworkX asks the same two questions in the same order, so a graph that fails the degree test
is answered without the connectivity test, and the null graph, which passes it vacuously,
raises as NetworkX's connectivity test raises.
"""

import numpy as np

from ._helpers import undirected_degrees
from .components._labels import component_labels, count_roots
from .exceptions import PointlessConcept

__all__ = ["has_eulerian_path", "is_eulerian", "is_semieulerian"]


def _connected(G):
    """`nx.is_connected`, or `nx.is_weakly_connected` when directed, by FastSV's labels.

    A directed graph is Eulerian when it is balanced and strongly connected, as NetworkX tests
    it. A balanced graph's every edge lies on a cycle, so each of its weak components is a
    strong one, and the weak test answers for the strong one there.
    """
    if len(G) == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    return count_roots(component_labels(G._A, directed=G.is_directed())) == 1


def _imbalance(G):
    """Each node's out-degree less its in-degree (directed) or its degree (undirected), by id.

    A self-loop adds one to both of a directed node's degrees, and two to an undirected one's.
    """
    if G.is_directed():
        out = G.get_property("row_degrees+").to_dense(fill_value=0, dtype=np.int64)
        return out - G.get_property("column_degrees+").to_dense(fill_value=0, dtype=np.int64)
    return undirected_degrees(G).to_dense(fill_value=0, dtype=np.int64)


def _balanced(G, imbalance):
    if G.is_directed():
        return not imbalance.any()
    return not (imbalance % 2).any()  # no node of odd degree


def is_eulerian(G):
    return _balanced(G, _imbalance(G)) and _connected(G)


def _has_path_if_not_eulerian(G, imbalance, source):
    """NetworkX's test for an Eulerian path, on a graph it has found not Eulerian."""
    sid = None if source is None else G._key_to_id[source]
    if G.is_directed():
        if sid is not None and imbalance[sid] != 1:
            return False  # a path starts where out-degree exceeds in-degree by one
        if (np.abs(imbalance) > 1).any():
            return False
        starts = int(np.count_nonzero(imbalance == 1))
        ends = int(np.count_nonzero(imbalance == -1))
        return starts <= 1 and ends <= 1 and _connected(G)
    if sid is not None and imbalance[sid] % 2 != 1:
        return False  # a path starts at a node of odd degree
    return int(np.count_nonzero(imbalance % 2)) == 2 and _connected(G)


def has_eulerian_path(G, source=None):
    """`source` must be a node of `G`, or None."""
    imbalance = _imbalance(G)
    if _balanced(G, imbalance) and _connected(G):
        return True
    return _has_path_if_not_eulerian(G, imbalance, source)


def is_semieulerian(G):
    imbalance = _imbalance(G)
    if _balanced(G, imbalance) and _connected(G):
        return False
    return _has_path_if_not_eulerian(G, imbalance, None)
