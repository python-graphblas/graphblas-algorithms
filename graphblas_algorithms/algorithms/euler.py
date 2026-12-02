"""Eulerian predicates: a test of the degrees, then, if it passes, one of connectivity.

NetworkX asks the same two questions in the same order, so a graph that fails the degree test
is answered without the connectivity test, and the null graph, which passes it vacuously,
raises as NetworkX's connectivity test raises.
"""

import numpy as np

from ._helpers import undirected_degrees
from .components._labels import component_labels, count_roots
from .exceptions import PointlessConcept

__all__ = [
    "eulerian_circuit",
    "eulerian_path",
    "has_eulerian_path",
    "is_eulerian",
    "is_semieulerian",
]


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


def _has_path_if_not_eulerian(G, imbalance, sid):
    """NetworkX's test for an Eulerian path from the id `sid`, on a graph that is not Eulerian."""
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
    sid = None if source is None else G._key_to_id[source]
    return _has_path_if_not_eulerian(G, imbalance, sid)


def is_semieulerian(G):
    imbalance = _imbalance(G)
    if _balanced(G, imbalance) and _connected(G):
        return False
    return _has_path_if_not_eulerian(G, imbalance, None)


def _finished(G, start):
    """Hierholzer's algorithm from the id `start`: the node ids in the order they finish.

    The caller has made sure a walk from `start` can take every edge once: every degree even
    (in-degree equal to out-degree) and `G` connected for a circuit, or `start` an end of a
    path. The walk is extended from the last node that has an edge left, by its first unused
    edge in id order, and a node with none left is finished. The finished nodes run from the
    walk's far end back to `start`, a walk too. An undirected edge is stored both ways, and
    taking it one way uses up the other. A directed graph is walked against its edges, by
    predecessors, so that its finished nodes run along them, as NetworkX's walk of the
    reversed graph has them.
    """
    if G.is_directed():
        indptr, others, _ = G._A.to_csc()
    else:
        indptr, others, _ = G._A.to_csr()
    indptr = indptr.astype(np.int64)
    others = others.astype(np.int64)
    if not G.is_directed():
        # The stored edges are sorted by row, then column, so the k-th edge by column, then
        # row, is the k-th edge turned around (`A` is symmetric; a self-loop is its own).
        rows = np.repeat(np.arange(len(G)), np.diff(indptr))
        twin = np.empty(others.size, np.int64)
        twin[np.lexsort((rows, others))] = np.arange(others.size)
        twin = twin.tolist()
    nexts = indptr[:-1].tolist()
    ends = indptr[1:].tolist()
    others = others.tolist()
    used = bytearray(len(others))
    stack = [start]
    finished = []
    while stack:
        v = stack[-1]
        p = nexts[v]
        end = ends[v]
        while p < end and used[p]:
            p += 1
        if p == end:
            nexts[v] = p
            finished.append(stack.pop())
        else:
            nexts[v] = p + 1
            used[p] = 1
            if not G.is_directed():
                used[twin[p]] = 1
            stack.append(others[p])
    return finished


def eulerian_circuit(G, source=None):
    """The node ids of an Eulerian circuit from the id `source` (any node if None), or None.

    None where `G` is not Eulerian; the null graph raises as `is_eulerian` does. The finished
    nodes are such a circuit, both ways round.
    """
    if not is_eulerian(G):
        return None
    return _finished(G, 0 if source is None else source)


def eulerian_path(G, source=None):
    """The node ids of an Eulerian path from the id `source`, or None if there is none.

    With `source` None the path starts where one must, at the node with one more out-edge
    than in-edges or at a node of odd degree, unless `G` is Eulerian, when any node will do.
    An undirected path is walked from its start, so its finished nodes are turned around; a
    directed one, walked against its edges, from its end.
    """
    imbalance = _imbalance(G)
    if _balanced(G, imbalance) and _connected(G):
        walk = _finished(G, 0 if source is None else source)
        return walk if G.is_directed() else walk[::-1]
    if not _has_path_if_not_eulerian(G, imbalance, source):
        return None
    if G.is_directed():
        return _finished(G, int(np.flatnonzero(imbalance == -1)[0]))
    if source is None:
        source = int(np.flatnonzero(imbalance % 2 == 1)[0])
    return _finished(G, source)[::-1]
