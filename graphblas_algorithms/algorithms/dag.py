import numpy as np
from graphblas import Vector, replace
from graphblas.semiring import any_pair

from ._bfs import _adjacency, _bfs_plain, _visited
from .components.strongly_connected import _WALK_ROUND, _Budget

__all__ = ["ancestors", "descendants", "is_acyclic", "is_aperiodic"]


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
    cache = G._cache
    if (cached := cache.get("is_acyclic")) is not None:
        return cached
    A = G._A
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


def is_aperiodic(G):
    """Whether the lengths of the cycles of a strongly connected `G` have no common factor above 1.

    In a strongly connected graph every walk from node 0 to a node `v` has the same length
    modulo the period (the greatest common divisor of the cycle lengths), so with `level[v]`
    the length of any one of them, the period divides `level[u] + 1 - level[v]` for every edge
    `(u, v)`. And the gcd of that over the edges divides every cycle's length, the sum of it
    around the cycle. So that gcd is the period; the edges of the walk's own tree give 0, and a
    self-loop 1. `G` must be strongly connected and have a node.
    """
    level = _levels(G)
    rows, cols, _values = G._A.to_coo(values=False)
    return int(np.gcd.reduce(level[rows] + 1 - level[cols])) == 1


def _levels(G):
    """Each node's depth in a breadth-first walk from node 0, which must reach every node.

    A GraphBLAS round a level; a long thin walk, as around a cycle, goes to a walk in Python
    instead, priced as `is_strongly_connected`'s walks are.
    """
    A = _adjacency(G)
    n = A.nrows
    budget = _Budget(n + A.nvals)
    level = _visited(Vector(np.int64, n, name="level"))
    q = Vector(bool, n, name="q")
    level[0] = 0
    q[0] = True
    depth = 0
    budget.start()
    while True:
        q(~level.S, replace) << any_pair(q @ A)
        if q.nvals == 0:
            return level.to_dense()
        if not budget.spend(_WALK_ROUND, q.nvals):
            return _sequential_levels(A)
        depth += 1
        level(q.S) << depth


def _sequential_levels(A):
    """`_levels` by a queue in Python, for walks with many thin levels."""
    indptr, indices, _values = A.to_csr()
    indptr = indptr.tolist()
    indices = indices.tolist()
    level = [-1] * A.nrows
    level[0] = 0
    queue = [0]
    for u in queue:  # the queue grows as it is read
        depth = level[u] + 1
        for w in indices[indptr[u] : indptr[u + 1]]:
            if level[w] < 0:
                level[w] = depth
                queue.append(w)
    return np.array(level, np.int64)
