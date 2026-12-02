"""Distance regularity, checked pair by pair with walks from blocks of nodes.

NetworkX visits the pairs `(u, v)` of `combinations_with_replacement(G, 2)` and, for each, counts
the neighbors of `v` one step nearer to `u` (`c`) and one step farther (`b`). It raises at the
first pair whose distance exceeds `8 log2(n) / 3`, or whose `(b, c)` differs from the first pair's
at that distance. Here a breadth-first walk from each node of a block gives those counts for every
pair at once, as each level's product with the adjacency matrix. The pairs are read in the
order of the matrix, not of the nodes, and a graph with any pair too far apart or with differing
counts raises, with whichever of the two messages fits the first such pair found.
"""

import math

import numpy as np
from graphblas import Matrix, dtypes, unary
from graphblas.semiring import plus_pair

from .components import _labels
from .exceptions import GraphBlasAlgorithmException, PointlessConcept
from .regular import is_regular

__all__ = ["intersection_array"]

# Entries of the dense distance and count arrays one block may hold.
_BUDGET = 2**22

# NetworkX's two messages: the period marks a graph not regular, not connected, or of too large
# a diameter; its absence, a pair whose counts differ from the first pair's at its distance.
# Which one a graph raises can differ from NetworkX's, as it depends on the order of the pairs.
_NOT_REGULAR = "Graph is not distance regular."
_INCONSISTENT = "Graph is not distance regular"


class NotDistanceRegular(GraphBlasAlgorithmException):
    pass


def _counts(A, start, stop, farthest):
    """Distances and `(b, c)` counts from the nodes `start:stop` to the nodes `start:`.

    Levels past `farthest` are not walked: their distance is given as `farthest + 1`.
    """
    n = A.nrows
    s = stop - start
    sources = np.arange(start, stop, dtype=np.uint64)
    frontier = Matrix.from_coo(np.arange(s, dtype=np.uint64), sources, True, nrows=s, ncols=n)
    seen = frontier.dup()
    D = Matrix(dtypes.INT64, s, n)
    D(frontier.S) << 0
    B = Matrix(dtypes.INT64, s, n)
    C = Matrix(dtypes.INT64, s, n)
    previous = None
    level = 0
    while frontier.nvals and level <= farthest + 1:
        # Each node's neighbors at `level`: the nodes beside it lie one level nearer or farther.
        Y = plus_pair[dtypes.INT64](frontier @ A).new()
        if previous is not None:
            B(previous.S) << Y  # b of the level before: its neighbors at this level
        if level > farthest:
            break  # only those counts were wanted from the level past `farthest`
        fresh = Y.dup(mask=~seen.S)
        C(fresh.S) << fresh  # c of the next level: its neighbors at this level
        D(fresh.S) << level + 1
        seen(fresh.S) << True
        previous = frontier
        frontier = unary.one[bool](fresh).new()
        level += 1
    D = D[:, start:].new().to_dense(fill_value=farthest + 1)
    B = B[:, start:].new().to_dense(fill_value=0)
    C = C[:, start:].new().to_dense(fill_value=0)
    return D, B, C


def intersection_array(G):
    """NetworkX's `(b, c)` of undirected `G`, or raise NotDistanceRegular."""
    n = len(G)
    if n == 0:
        raise PointlessConcept("Graph has no nodes.")
    if not is_regular(G) or _labels.count_roots(_labels.component_labels(G._A)) != 1:
        raise NotDistanceRegular(_NOT_REGULAR)
    # NetworkX's bound on the diameter, computed as there: `log(n, 2)` can round otherwise
    # than `log2(n)`, and a diameter at the bound would then be judged otherwise.
    limit = (8 * math.log(n, 2)) / 3  # noqa: FURB163
    farthest = math.floor(limit)
    A = unary.one[bool](G.get_property("offdiag")).new()
    first_b = np.full(farthest + 2, -1, np.int64)
    first_c = np.full(farthest + 2, -1, np.int64)
    diameter = 0
    start = 0
    size = 1  # the first pairs often decide, so the first blocks are small
    while start < n:
        stop = min(n, start + size)
        D, B, C = _counts(A, start, stop, farthest)
        # The pairs (u, v) with v not before u.
        later = np.arange(n - start) >= np.arange(stop - start)[:, None]
        d, b, c = D[later], B[later], C[later]
        if (d > limit).any():
            raise NotDistanceRegular(_NOT_REGULAR)
        distances, first = np.unique(d, return_index=True)
        unset = first_b[distances] < 0
        first_b[distances[unset]] = b[first[unset]]
        first_c[distances[unset]] = c[first[unset]]
        if ((b != first_b[d]) | (c != first_c[d])).any():
            raise NotDistanceRegular(_INCONSISTENT)
        diameter = max(diameter, int(d.max()))
        start = stop
        size = int(min(2 * size, max(1, _BUDGET // n)))
    return first_b[:diameter].tolist(), first_c[1 : diameter + 1].tolist()
