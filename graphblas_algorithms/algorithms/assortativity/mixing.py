import math

import numpy as np
from graphblas import Matrix, binary, dtypes, monoid, unary
from graphblas.semiring import plus_pair, plus_second

from .._helpers import _ADVICE, undirected_degrees
from ..exceptions import IntegerOverflowError

__all__ = [
    "attribute_mixing_counts",
    "check_int_sums",
    "degree_mixing_counts",
    "degree_pairs",
    "degrees",
    "sums_are_exact",
]


def _sum_type(G):
    """The type `G`'s values are added in.

    INT64 for integers and booleans, FP64 for floats, FC64 for complex values. Integer sums
    are bounded separately (`check_int_sums`).
    """
    kind = G._A.dtype.np_type.kind
    if kind == "c":
        return dtypes.FC64
    if kind == "f":
        return dtypes.FP64
    return dtypes.INT64


# Rounded to FP64, each of k nonnegative terms and each partial sum of them is off by at most
# 2**-53 of itself, so their FP64 sum is within a factor 1 +- 2k * 2**-53 of the exact one:
# within 2**-12 for any k a graph here can have. A computed bound below this is below 2**63.
_SAFE_BOUND = 2.0**63 * (1 - 2.0**-10)


def check_int_sums(G, bounds, what):
    """Raise IntegerOverflowError unless an integer sum of `G`'s values stays inside INT64.

    `bounds` is a callable giving, from the absolute values of `G`'s matrix in FP64, a Vector
    whose entry for each node bounds the absolute value of each partial sum of that node's
    sum (the sum of the absolute values of its terms). It is called only when the cheap bound,
    `cheap` times the heaviest absolute value, could reach 2**63. `what` names the sum.
    """
    A = G._A
    if A.dtype.np_type.kind not in "iu":
        return
    least, greatest = G.get_properties("min_element+ max_element+")
    heaviest = max(-int(least.get(0)), int(greatest.get(0)))
    cheap, bound = bounds
    if cheap * heaviest < 2**63:
        return
    largest = bound(unary.abs[dtypes.FP64](A).new()).reduce(monoid.max).get(0.0)
    if largest >= _SAFE_BOUND:
        raise IntegerOverflowError(
            f"integer edge weights give a node {what} of up to {largest:.4g} in absolute "
            f"value, so a sum of them could reach 2**63, {_ADVICE}"
        )


def _degree_bounds(G, kind):
    """`check_int_sums`'s bounds for the weighted degrees of `kind` (see `degrees`)."""
    A = G._A
    nvals = A.nvals

    def bound(absA):
        if kind == "in":
            return absA.reduce_columnwise(monoid.plus).new()
        rv = absA.reduce_rowwise(monoid.plus).new()
        if kind == "in+out":
            rv(binary.plus) << absA.reduce_columnwise(monoid.plus)
        elif kind is None and G.get_property("has_self_edges"):
            rv(binary.plus) << unary.abs[dtypes.FP64](G.get_property("diag"))
        return rv

    # A node's degree adds each of its values at most twice: a self-loop's, or an arc both ways.
    return 2 * nvals, bound


def degrees(G, kind=None, *, weighted=False):
    """Each node's degree by id as a dense NumPy array, 0 for a node without such edges.

    `kind` is "out", "in" or "in+out" on a directed graph and None on an undirected one, where
    a self-loop counts at both of its ends, as in NetworkX. A weighted degree adds the values
    (`_sum_type`); NetworkX starts its sums at the integer 0, so a float degree is never -0.0.
    """
    A = G._A
    if weighted:
        dtype = _sum_type(G)
        check_int_sums(G, _degree_bounds(G, kind), "a weighted degree")
        plus = monoid.plus[dtype]
        if kind is None:
            rv = A.reduce_rowwise(plus).new()
            if G.get_property("has_self_edges"):
                rv(binary.plus[dtype]) << G.get_property("diag")
        elif kind == "out":
            rv = A.reduce_rowwise(plus).new()
        elif kind == "in":
            rv = A.reduce_columnwise(plus).new()
        else:
            rv = A.reduce_rowwise(plus).new()
            rv(binary.plus[dtype]) << A.reduce_columnwise(plus)
    else:
        dtype = dtypes.INT64
        if kind is None:
            rv = undirected_degrees(G)
        elif kind == "out":
            rv = G.get_property("row_degrees+")
        elif kind == "in":
            rv = G.get_property("column_degrees+")
        else:
            rv = G.get_property("row_degrees+").dup(dtype)
            rv(binary.plus[dtype]) << G.get_property("column_degrees+")
    rv = rv.to_dense(fill_value=0, dtype=dtype)
    if dtype.np_type.kind in "fc":
        rv = rv + 0.0  # -0.0 becomes 0.0; a new array, as `to_dense` may give a read-only view
    return rv


def sums_are_exact(G, factor=1):
    """True when no sum of `G`'s values, each taken up to `factor` times, is rounded in FP64.

    Integers and booleans are added exactly (`check_int_sums` bounds them). Floats that are
    all multiples of one power of two, 2**-p, add exactly in any order while their absolute
    values times `factor` sum to at most 2**(53 - p): every partial sum is then a multiple of
    2**-p that FP64 holds. Then a sum here equals NetworkX's, which adds them in another order.
    """
    A = G._A
    kind = A.dtype.np_type.kind
    if kind in "biu":
        return True
    if kind != "f":
        return False
    values = A.to_coo(rows=False, columns=False)[2].astype(np.float64)
    if not np.isfinite(values).all():
        return False
    values = values[values != 0]
    if values.size == 0:
        return True
    mantissa, exponent = np.frexp(values)  # values = mantissa * 2**exponent, 0.5 <= |m| < 1
    digits = np.abs(np.ldexp(mantissa, 53)).astype(np.int64)  # exact 53-bit integers
    lowest_bit = np.frexp((digits & -digits).astype(np.float64))[1] - 1
    p = max(0, -int((exponent - 53 + lowest_bit).min()))
    total = np.abs(values).sum() * factor  # compared with headroom, so its rounding is harmless
    return math.ldexp(total, p) <= 2.0**52


def degree_mixing_counts(G, xdeg, ydeg, ids=None):
    """Count the degree pairs `(xdeg[u], ydeg[v])` over the stored edges `(u, v)`.

    Only edges with both ends in `ids` (every node when None) count, as NetworkX's
    `node_degree_xy` keeps them. An undirected edge is stored both ways and a self-loop once,
    so each is counted as NetworkX yields it. Returns the distinct degrees of the nodes in `ids`,
    sorted, and a square Matrix of counts indexed by position in them, x-degree by row.
    """
    n = len(G)
    if ids is None:
        ids = np.arange(n, dtype=np.int64)
    values, codes = np.unique(np.concatenate([xdeg[ids], ydeg[ids]]), return_inverse=True)
    k = values.size
    if k == 0:
        return values, Matrix(dtypes.INT64, 0, 0)
    xcodes, ycodes = codes[: ids.size], codes[ids.size :]
    return values, _pair_counts(G, ids, xcodes, ids, ycodes, k)


def _pair_counts(G, xids, xcodes, yids, ycodes, k):
    """A k x k Matrix counting `(xcodes[u], ycodes[v])` over the stored edges `(u, v)`.

    Only edges from a node in `xids` to a node in `yids` count; the codes are given by
    position in those arrays.
    """
    n = len(G)
    Px = Matrix.from_coo(xids, xcodes, 1, dtype=dtypes.INT64, nrows=n, ncols=k)
    Py = Matrix.from_coo(yids, ycodes, 1, dtype=dtypes.INT64, nrows=n, ncols=k)
    # B[u, j]: the neighbors v of u in `yids` with code j. The rows of Px are the nodes in
    # `xids`, so the second product keeps only edges that start there.
    B = plus_pair[dtypes.INT64](G._A @ Py).new()
    return plus_second[dtypes.INT64](Px.T @ B).new()


def attribute_mixing_counts(G, codes, k, ids=None):
    """Count the pairs `(codes[u], codes[v])` over the stored edges `(u, v)` with `u` in `ids`.

    `codes` gives each node, by id, a code below `k`. Only an edge's first end must be in `ids`
    (every node when None), as NetworkX's `node_attribute_xy` keeps them; an undirected edge is
    stored both ways and a self-loop once, as it yields them. Returns a k x k Matrix of counts,
    the code of the first end by row.
    """
    every = np.arange(len(G), dtype=np.int64)
    if ids is None:
        ids = every
    return _pair_counts(G, ids, codes[ids], every, codes, k)


def degree_pairs(G, xdeg, ydeg, ids=None):
    """The degree pairs `(xdeg[u], ydeg[v])` over the stored edges, as two NumPy arrays.

    The pairs of `degree_mixing_counts`, one per edge, by `u` then `v` in id order.
    """
    rows, cols, _ = G._A.to_coo(values=False)
    if ids is not None:
        inside = np.zeros(len(G), bool)
        inside[ids] = True
        keep = inside[rows] & inside[cols]
        rows = rows[keep]
        cols = cols[keep]
    return xdeg[rows], ydeg[cols]
