import numpy as np
from graphblas import Vector, binary, dtypes
from graphblas.semiring import plus_second, plus_times

from .mixing import _sum_type, check_int_sums, degrees

__all__ = ["neighbor_degree_sums"]


def _kind(G, which):
    # On an undirected graph NetworkX takes `G.degree` whatever `source` and `target` say.
    return which if G.is_directed() else None


def neighbor_degree_sums(G, neighbors, target, *, weighted=False):
    """Sum each node's neighbors' `target` degrees, as dense NumPy arrays by id.

    `neighbors` is "out" (successors), "in" (predecessors) or "in+out" (both, a neighbor both
    ways counted twice) on a directed graph; an undirected graph's neighbors are its adjacency,
    a self-loop's node once. The target degrees are edge counts; when `weighted` each term is
    multiplied by the weight of the edge it crosses. Returns the sums and whether each node has
    a neighbor, which tells an empty sum (NetworkX's integer 0) from one that is zero.
    """
    A = G._A
    t = degrees(G, _kind(G, target))
    if not G.is_directed() or neighbors == "out":
        transposed = [False]
    elif neighbors == "in":
        transposed = [True]
    else:
        transposed = [False, True]
    parts = [A.T if T else A for T in transposed]
    if weighted:
        dtype = _sum_type(G)
        semiring = plus_times[dtype]
        if A.dtype.np_type.kind in "iu":
            tf = Vector.from_dense(t, dtype=dtypes.FP64)  # exact: a degree is below 2**53

            def bound(absA):
                # A partial sum of w * t over a node's neighbors is at most the sum of |w| * t.
                rv = Vector(dtypes.FP64, A.nrows)
                for T in transposed:
                    rv(binary.plus) << plus_times[dtypes.FP64]((absA.T if T else absA) @ tf)
                return rv

            cheap = len(parts) * A.nvals * max(1, int(t.max(initial=0)))
            check_int_sums(G, (cheap, bound), "a sum of weight times neighbor degree")
    else:
        dtype = dtypes.INT64
        semiring = plus_second[dtype]
    t = Vector.from_dense(t, dtype=dtype)
    sums = np.zeros(len(G), dtype.np_type)
    has_neighbor = np.zeros(len(G), bool)
    for M in parts:
        ids, vals = semiring(M @ t).new().to_coo()
        sums[ids] += vals
        has_neighbor[ids] = True
    return sums, has_neighbor
