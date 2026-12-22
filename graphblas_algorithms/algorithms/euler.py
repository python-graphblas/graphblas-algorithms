import numpy as np
from graphblas import Vector

from ._helpers import as_graph, undirected_degrees
from .components._labels import component_labels, count_roots
from .exceptions import NoPath, PointlessConcept

__all__ = [
    "eulerian_circuit",
    "eulerian_path",
    "has_eulerian_path",
    "is_eulerian",
    "is_semieulerian",
]


def _imbalance(G):
    """Per node, what keeps a circuit from existing: out-degree less in-degree, or odd degree."""
    if G.is_directed():
        out_degrees, in_degrees = G.get_properties("row_degrees+ column_degrees+")
        return out_degrees.to_dense(0) - in_degrees.to_dense(0)
    return undirected_degrees(G).to_dense(0) % 2


def _is_connected(G):
    """Whether `G` is connected, along edges in either direction.

    When every node's in-degree is its out-degree, this makes `G` strongly connected too.
    """
    if len(G) == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    return count_roots(component_labels(G._A, directed=G.is_directed())) == 1


def _path_ends(G, source):
    """The nodes where an Eulerian path from `source` starts and ends, by id, or None."""
    eulerian = is_eulerian(G)
    source = None if source is None else G._key_to_id[source]
    if eulerian:
        start = 0 if source is None else source
        return start, start
    imbalance = _imbalance(G)
    unbalanced = np.flatnonzero(imbalance)
    if unbalanced.size != 2 or not _is_connected(G):
        return None
    start, end = unbalanced.tolist()
    if G.is_directed():
        if imbalance[start] < 0:
            start, end = end, start
        if imbalance[start] != 1:
            return None
    if source is None or source == start:
        return start, end
    if source == end and not G.is_directed():
        return end, start
    return None


def is_eulerian(G):
    """Whether a closed walk can take every edge once."""
    G = as_graph(G)
    return not _imbalance(G).any() and _is_connected(G)


def has_eulerian_path(G, source=None):
    """Whether a walk, closed or not, can take every edge once, starting at `source` if given."""
    G = as_graph(G)
    return _path_ends(G, source) is not None


def is_semieulerian(G):
    """Whether a walk can take every edge once, but no closed walk can."""
    G = as_graph(G)
    ends = _path_ends(G, None)
    return ends is not None and ends[0] != ends[1]


def eulerian_circuit(G, source=None):
    """A closed walk that takes every edge once, as the row numbers of its nodes in order.

    It starts and ends at `source`, or at any node if None. Raises NoPath if there is none.
    """
    G = as_graph(G)
    if not is_eulerian(G):
        raise NoPath("G is not Eulerian.")
    end = 0 if source is None else G._key_to_id[source]
    return Vector.from_dense(_walk_to(G, end), name="eulerian_circuit")


def eulerian_path(G, source=None):
    """A walk that takes every edge once, as the row numbers of its nodes in order.

    It starts at `source` if given. Raises NoPath if there is none.
    """
    G = as_graph(G)
    ends = _path_ends(G, source)
    if ends is None:
        raise NoPath("Graph has no Eulerian paths.")
    return Vector.from_dense(_walk_to(G, ends[1]), name="eulerian_path")


def _walk_to(G, end):
    """The nodes of an Eulerian walk that ends at the id `end`, by Hierholzer's algorithm.

    Walk backwards from `end` along unused edges. When a node has none left, it is the next node
    of the answer, and the walk goes on from the node before it.
    """
    directed = G.is_directed()
    indptr, neighbors, _ = G._A.to_csc() if directed else G._A.to_csr()
    if not directed:
        # An edge is stored in both directions, and using one uses up the other. The k-th entry
        # by column is the k-th by row turned around, as the matrix is symmetric.
        twin = np.empty(neighbors.size, np.int64)
        twin[np.argsort(neighbors, kind="stable")] = np.arange(neighbors.size)
        twin = twin.tolist()
    position = indptr[:-1].tolist()
    stop = indptr[1:].tolist()
    neighbors = neighbors.tolist()
    used = bytearray(len(neighbors))
    walk = []
    stack = [end]
    while stack:
        node = stack[-1]
        k = position[node]
        while k < stop[node] and used[k]:
            k += 1
        position[node] = k + 1
        if k >= stop[node]:
            walk.append(stack.pop())
        else:
            if not directed:
                used[twin[k]] = 1
            stack.append(neighbors[k])
    return np.array(walk)
