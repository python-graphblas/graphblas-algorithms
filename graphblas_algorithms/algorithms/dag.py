from graphblas import Vector, replace
from graphblas.semiring import any_pair

from ..classes._utils import current_snapshot
from ._bfs import _bfs_plain

__all__ = ["ancestors", "descendants", "is_acyclic"]


def descendants(G, source):
    rv = _bfs_plain(G, source, name="descendants")
    index = G._key_to_id[source]
    del rv[index]
    return rv


def ancestors(G, source):
    rv = _bfs_plain(G, source, transpose=True, name="ancestors")
    index = G._key_to_id[source]
    del rv[index]
    return rv


def is_acyclic(G):
    """Whether this directed graph has no cycle; a self-loop is a cycle.

    Kahn's algorithm a round at a time: peel every node with no surviving predecessor, and
    whatever survives when nothing can be peeled is on a cycle. One vector-matrix product per
    round, as many rounds as the longest path, so the answer is cached on the graph.
    """
    snapshot = current_snapshot(G)  # the matrix and the cache the answer is kept in
    cache, A = snapshot._properties, snapshot._A
    if (cached := cache.get("is_acyclic")) is not None:
        return cached
    alive = Vector(bool, size=A.nrows, name="alive")
    alive << True
    while alive.nvals > 0:
        # In-degree counted over surviving predecessors only. A surviving node missing from
        # this result has none left, so it is the next to peel.
        indegrees = any_pair[bool](alive @ A).new(mask=alive.S, name="indegrees")
        peel = alive.dup(mask=~indegrees.S, name="peel")
        if peel.nvals == 0:
            cache["is_acyclic"] = False
            return False
        alive(~peel.S, replace) << alive
    cache["is_acyclic"] = True
    return True
