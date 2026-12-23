import math

import numpy as np
from graphblas import Matrix, Vector, binary, monoid, replace, unary
from graphblas.semiring import any_first, any_pair, any_second, min_plus

from ._bfs import _visited
from ._helpers import as_undirected_graph, axb_options, checked_sum_type
from .exceptions import Unbounded

__all__ = ["local_bridges"]


def local_bridges(G):
    """The edges of an undirected graph whose ends share no neighbor, as a boolean Matrix.

    Each edge is there in both directions. A node with a self-loop is its own neighbor, so none of
    its edges is a local bridge.
    """
    G = as_undirected_graph(G)
    A = G._A
    shared = any_pair[bool](A @ A).new(mask=A.S, **axb_options(A.S, "dot"))
    return unary.one[bool](A).new(mask=~shared.S, name="local_bridges")


def detour_lengths(G, sources, targets, *, weighted):
    """Yield, for each edge, the length of the shortest path between its ends that avoids it.

    `sources` and `targets` are arrays of the ids of the edges' ends. The length is infinite for
    a bridge, which costs a search of all it can reach. Raises Unbounded if a weight is negative,
    since a path can go back and forth on that edge.
    """
    if len(sources) == 0:
        return
    if weighted:
        if G.get_property("min_element+").get() < 0:
            raise Unbounded("Negative cycle detected.")
        dtype = checked_sum_type(G, "path")
    A = G.get_property("A")
    # Each row of a batch can fill up.
    size = max(1, 2**22 // len(G))
    for i in range(0, len(sources), size):
        us, vs = sources[i : i + size], targets[i : i + size]
        rows = np.arange(len(us))
        S = Matrix.from_coo(rows, us, True, nrows=len(us), ncols=len(G))
        T = Matrix.from_coo(rows, vs, True, nrows=len(us), ncols=len(G))
        # Leave each source by its other edges. As it is at 0, no path comes back to use this one.
        F = A[us, :].new(mask=~T.S)
        yield from _least_sums(A, F, S, T, dtype) if weighted else _fewest_edges(A, F, S, T)


def _fewest_edges(A, F, S, T):
    """The number of edges to the entry of `T` in each row, breadth first from the row of `F`."""
    F = unary.one[bool](F).new()
    seen = _visited(binary.lor(F | S).new())
    lengths = np.full(F.nrows, math.inf, object)
    searching = Vector.from_scalar(True, F.nrows)
    length = 1
    while F.nvals:
        length += 1
        F(~seen.S, replace) << any_pair[bool](F @ A)
        rows, _, _ = F.dup(mask=T.S).to_coo(values=False)
        if len(rows):
            lengths[rows] = length
            del searching[rows]
            F << any_second[bool](searching.diag() @ F)
        seen(F.S) << True
    return lengths.tolist()


def _least_sums(A, F, S, T, dtype):
    """The least sum of weights to the entry of `T` in each row, by Bellman-Ford from `F`."""
    F = F.dup(dtype)
    D = _visited(F.dup())
    D(S.S) << 0
    while True:
        F = _keep_less(min_plus[dtype](F @ A).new(), D)
        D(F.S) << F
        # No weight is negative, so only what is nearer than the target can shorten its path.
        found = D.dup(mask=T.S).reduce_rowwise(monoid.min).new()
        F = _keep_less(F, any_first[dtype](found.diag() @ F).new())
        if F.nvals == 0:
            lengths = np.full(F.nrows, math.inf, object)
            rows, values = found.to_coo()
            lengths[rows] = values.tolist()
            return lengths.tolist()


def _keep_less(F, D):
    """The entries of `F` that are less than `D`'s, or where `D` has none."""
    # Not "greater or equal", which would keep a NaN for ever.
    not_less = unary.lnot(binary.lt(F & D).new()).new()
    return F.dup(mask=~not_less.V)
