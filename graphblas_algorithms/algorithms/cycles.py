"""The girth: the length of a shortest cycle, found by breadth-first walks from blocks of nodes.

A walk from `s` that reaches level `d` finds an edge between two nodes of level `d`, a closed
walk of odd length `2d + 1`, or a node of level `d + 1` with two neighbors at level `d`, of even
length `2d + 2`; either holds a cycle no longer, and the walk from a node of a shortest cycle
finds that cycle's length. So the girth is the least length any walk finds, and a walk need not
go deeper than a cycle already found allows, as in NetworkX.
"""

import math

import numpy as np
from graphblas import Matrix, binary, dtypes, monoid, select, unary
from graphblas.semiring import plus_pair

from .components import _labels

__all__ = ["girth"]

# Entries one block of walks may hold in a level's product (about 16 bytes each).
_BUDGET = 2**24


def _shortest_closed(A, start, stop, depth, best):
    """The shortest closed walk the walks from `start:stop` find within `depth` levels.

    Returns (length or `best`, whether every walk ran out of nodes first, entries per walk), or
    None and the entries per walk if a level outgrew the budget, to be walked in smaller blocks.
    """
    n = A.nrows
    s = stop - start
    rows = np.arange(s, dtype=np.uint64)
    seen = Matrix.from_coo(rows, np.arange(start, stop, dtype=np.uint64), True, nrows=s, ncols=n)
    frontier = A[start:stop, :].new()  # level 1
    peak = frontier.nvals
    d = 1
    while d <= depth and 2 * d + 1 < best and frontier.nvals:
        # Each node's neighbors at level `d`, for nodes not reached before level `d`.
        reached = plus_pair[dtypes.INT64](frontier @ A).new(mask=~seen.S)
        peak = max(peak, reached.nvals)
        if s > 1 and reached.nvals > 4 * _BUDGET:
            return None, False, peak / s
        if binary.pair(reached & frontier).new().nvals:  # an edge within level `d`
            return 2 * d + 1, False, peak / s
        fresh = reached.dup(mask=~frontier.S)
        if 2 * d + 2 < best and select.valuegt(fresh, 1).new().nvals:
            return 2 * d + 2, False, peak / s
        seen(frontier.S) << True
        frontier = unary.one[bool](fresh).new()
        d += 1
    return best, frontier.nvals == 0, peak / s


def girth(G):
    """The length of a shortest cycle in undirected `G`, or `math.inf` if it has none.

    A self-loop is a cycle of length 1, as NetworkX finds it.
    """
    if G.get_property("has_self_edges"):
        return 1
    A = unary.one[bool](G.get_property("offdiag")).new()
    n = A.nrows
    edges = A.nvals // 2
    if edges == 0 or edges == n - _labels.count_roots(_labels.component_labels(A)):
        return math.inf  # a forest
    degrees = A.reduce_rowwise(monoid.plus[dtypes.INT64]).new().to_dense(fill_value=0)
    per_walk = max(1.0, float((degrees * degrees).sum()) / n)
    best = math.inf
    depth = 1
    while True:
        # Levels up to `depth` from every node; past a found cycle only shorter ones are sought.
        exhausted = True
        start = 0
        while start < n:
            size = int(min(n - start, max(1, _BUDGET // max(per_walk, 1.0))))
            length, ran_out, per_walk = _shortest_closed(A, start, start + size, depth, best)
            if length is None:
                continue  # again, in a block the budget holds
            exhausted &= ran_out
            best = min(best, length)
            if best == 3:
                return 3
            start += size
        if best < math.inf:
            return best
        if exhausted:
            return math.inf  # pragma: no cover (a forest is found above)
        depth *= 2
