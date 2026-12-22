import math

import numpy as np
from graphblas import Matrix, binary, dtypes, monoid
from graphblas.semiring import plus_pair

from ._helpers import as_undirected_graph
from .cluster import total_triangles
from .components import _labels

__all__ = ["girth"]

# Entries that one level of a block of walks should hold, at about 16 bytes each.
_BUDGET = 2**24


def _shortest_cycle(A, start, stop, depth, best):
    """The shortest cycle found by walking `depth` levels from each of the nodes `start:stop`.

    A walk at level `d` closes a cycle of length `2 * d + 1` at an edge within the level, and one of
    `2 * d + 2` at a node with two neighbors in the level. The walk may join the cycle by a path, so
    the true cycle can be shorter, but a walk from a node of a shortest cycle finds its length.

    Returns the length, or `best` if none is shorter, and the entries per walk in the largest level.
    The length is None if a level is far over the budget.
    """
    size = stop - start
    nodes = np.arange(start, stop)
    seen = Matrix.from_coo(nodes - start, nodes, True, nrows=size, ncols=A.nrows)
    level = A[start:stop, :].new()
    peak = max(1, level.nvals)
    d = 1
    while d <= depth and 2 * d + 1 < best and level.nvals:
        # How many neighbors in this level each node of this level and the next has
        neighbors = plus_pair[dtypes.INT64](level @ A).new(mask=~seen.S)
        peak = max(peak, neighbors.nvals)
        if size > 1 and peak > 4 * _BUDGET:
            return None, peak / size
        if binary.pair(neighbors & level).new().nvals:
            return 2 * d + 1, peak / size
        # No edge is within the level, so `neighbors` is the next level
        if neighbors.reduce_scalar(monoid.max).get(0) > 1:
            return min(best, 2 * d + 2), peak / size
        seen(level.S) << True
        level = neighbors
        d += 1
    return best, peak / size


def girth(G):
    """The length of a shortest cycle in an undirected graph, or `math.inf` if it has none.

    A self-loop is a cycle of length 1.
    """
    G = as_undirected_graph(G, values=False)
    if G.get_property("has_self_edges"):
        return 1
    A = G._A
    n = A.nrows
    if A.nvals // 2 == n - _labels.count_roots(_labels.component_labels(A)):
        return math.inf  # a forest
    # Two steps from a node reach the sum of its neighbors' degrees
    degrees = G.get_property("degrees+")
    per_walk = (degrees @ degrees).get(0) / n
    depth = 1  # Walk deeper from every node only when no walk so far finds a cycle
    best = math.inf
    while best == math.inf:
        start = 0
        while start < n:
            size = min(n - start, max(1, int(_BUDGET / per_walk)))
            length, per_walk = _shortest_cycle(
                A, start, start + size, n if size == n else depth, best
            )
            if length is None:
                continue  # with smaller blocks
            if length <= 4:
                return 3 if length == 3 or total_triangles(G) > 0 else 4
            best = length
            start += size
        depth *= 2
    return best
