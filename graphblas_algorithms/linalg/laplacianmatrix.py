from graphblas import binary, dtypes, monoid, unary
from graphblas.semiring import plus_times

__all__ = [
    "laplacian_matrix",
    "normalized_laplacian_matrix",
]


def _laplacian_helper(G, nodelist=None, is_weighted=False, *, dtype=None):
    """The row sums and the matrix they are of, restricted to `nodelist`.

    Without `dtype`, integers and booleans are added in INT64, as a narrower type could overflow,
    and `D - A` is negative where an unsigned type cannot be. Others are added in their own type.
    """
    A = G._A
    if nodelist is not None:
        ids = G.list_to_ids(nodelist)
        A = A[ids, ids].new()
    if not is_weighted:
        A = unary.one(A).new()
    if dtype is None:
        dtype = dtypes.INT64 if A.dtype.np_type.kind in "biu" else A.dtype
    d = A.reduce_rowwise(monoid.plus[dtype]).new(name="d")
    return d, A


def _laplacian(d, A, name):
    D = d.diag(name="D")
    return binary.minus[d.dtype](D | A, left_default=0, right_default=0).new(name=name)


def laplacian_matrix(G, nodelist=None, is_weighted=False, *, name="laplacian_matrix"):
    """The matrix `D - A`, where the diagonal matrix `D` holds the sum of each row of `A`.

    `A` is the `adjacency_matrix`, so the sums are degrees (out-degrees if directed), or sums of
    weights with `is_weighted`. A missing entry is 0. The type is that of the weights, or INT64 if
    they are integers. `nodelist`, a list of labels, says which nodes to take and in what order;
    edges to other nodes then do not count.
    """
    d, A = _laplacian_helper(G, nodelist, is_weighted)
    return _laplacian(d, A, name)


def normalized_laplacian_matrix(
    G, nodelist=None, is_weighted=False, *, name="normalized_laplacian_matrix"
):
    """The Laplacian `D - A`, each entry divided by the square roots of its two nodes' degrees.

    That is `D**-0.5 @ (D - A) @ D**-0.5`, a float Matrix in which a missing entry is 0. The row and
    column of a node whose degree is 0 are empty. The arguments are those of `laplacian_matrix`.
    """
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
