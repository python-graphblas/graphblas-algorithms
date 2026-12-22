from graphblas import binary, dtypes, monoid, unary
from graphblas.semiring import plus_times

__all__ = [
    "laplacian_matrix",
    "normalized_laplacian_matrix",
]


def _laplacian_helper(G, nodelist=None, is_weighted=False):
    """The row sums and the matrix they are of, restricted to `nodelist`.

    Integers and booleans are added in INT64, as a narrower type could overflow, and `D - A` is
    negative where an unsigned type cannot be.
    """
    if G.is_multigraph():
        is_weighted = True  # XXX
    A = G._A
    if nodelist is not None:
        ids = G.list_to_ids(nodelist)
        A = A[ids, ids].new()
    if not is_weighted:
        A = unary.one(A).new()
    dtype = dtypes.INT64 if A.dtype.np_type.kind in "biu" else A.dtype
    d = A.reduce_rowwise(monoid.plus[dtype]).new(name="d")
    return d, A


def _laplacian(d, A, name):
    D = d.diag(name="D")
    return binary.minus[d.dtype](D | A, left_default=0, right_default=0).new(name=name)


def laplacian_matrix(G, nodelist=None, is_weighted=False, *, name="laplacian_matrix"):
    d, A = _laplacian_helper(G, nodelist, is_weighted)
    return _laplacian(d, A, name)


def normalized_laplacian_matrix(
    G, nodelist=None, is_weighted=False, *, name="normalized_laplacian_matrix"
):
    d, A = _laplacian_helper(G, nodelist, is_weighted)
    # A node whose weights sum to zero or inf is left out of the scaling, which zeroes its row and
    # column; NetworkX takes its 1 / sqrt(0) as 0.
    d_invsqrt = unary.sqrt(d.select("!=", 0).new()).new(name="d_invsqrt")
    d_invsqrt << unary.minv(d_invsqrt)
    d_invsqrt << d_invsqrt.select("!=", 0)
    # Not `d_invsqrt.outer(d_invsqrt)` masked by A: that takes time quadratic in the nodes.
    D_invsqrt = d_invsqrt.diag(name="D_invsqrt")
    L = plus_times(D_invsqrt @ _laplacian(d, A, "L")).new(name=name)
    L << plus_times(L @ D_invsqrt)
    return L
