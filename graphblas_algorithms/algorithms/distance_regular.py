import numpy as np
from graphblas import Matrix, dtypes, monoid
from graphblas.semiring import plus_pair

from ._helpers import as_undirected_graph
from .exceptions import GraphBlasAlgorithmException
from .regular import is_regular

__all__ = ["intersection_array", "is_distance_regular", "is_strongly_regular"]

# Entries that one level of a block of walks may hold.
_BUDGET = 2**22


class NotDistanceRegular(GraphBlasAlgorithmException):
    pass


def _common_value(counts, size):
    """The value that all `size` entries of `counts` share."""
    smallest = counts.reduce_scalar(monoid.min).get()
    if counts.nvals != size or smallest != counts.reduce_scalar(monoid.max).get():
        raise NotDistanceRegular("Graph is not distance regular.")
    return smallest


def _walk(A, start, stop):
    """The intersection array as seen from the nodes `start:stop`."""
    size = stop - start
    nodes = np.arange(start, stop)
    level = Matrix.from_coo(nodes - start, nodes, True, nrows=size, ncols=A.nrows)
    seen = level.dup()
    b, c = [], []
    # How many neighbors in the current level each node has
    neighbors = plus_pair[dtypes.INT64](level @ A).new()
    while True:
        farther = neighbors.dup(mask=~seen.S)
        if farther.nvals == 0:
            break
        c.append(_common_value(farther, farther.nvals))
        seen(farther.S) << True
        neighbors = plus_pair[dtypes.INT64](farther @ A).new()
        b.append(_common_value(neighbors.dup(mask=level.S), level.nvals))
        level = farther
    if seen.nvals != size * A.nrows:
        raise NotDistanceRegular("Graph is not distance regular.")  # nor connected
    return b, c


def intersection_array(G):
    """The intersection array `(b, c)` of a distance-regular graph.

    A connected graph is distance-regular if, for any nodes `u` and `v`, the distance `i` between
    them determines how many neighbors of `v` are at distance `i + 1` from `u`, which is `b[i]`,
    and how many are at distance `i - 1`, which is `c[i - 1]`. Self-loops are ignored if every
    node has one.

    Raises NotDistanceRegular if `G` is not distance-regular. This walks from every node.
    """
    G = as_undirected_graph(G)
    if not is_regular(G):
        raise NotDistanceRegular("Graph is not distance regular.")
    A = G.get_property("offdiag")
    n = A.nrows
    expected = None
    start = 0
    size = 1  # Most graphs fail at the first node
    while start < n:
        stop = min(n, start + size)
        found = _walk(A, start, stop)
        if expected is None:
            expected = found
        elif found != expected:
            raise NotDistanceRegular("Graph is not distance regular.")
        start = stop
        size = min(2 * size, max(1, _BUDGET // n))
    return expected


def is_distance_regular(G):
    """Whether `G` is distance-regular; see `intersection_array`."""
    G = as_undirected_graph(G)
    try:
        intersection_array(G)
    except NotDistanceRegular:
        return False
    return True


def is_strongly_regular(G):
    """Whether `G` is distance-regular with a diameter of 2."""
    G = as_undirected_graph(G)
    try:
        b, _ = intersection_array(G)
    except NotDistanceRegular:
        return False
    return len(b) == 2
