from graphblas import binary, dtypes, monoid, unary
from graphblas.semiring import plus_times

from ..algorithms._helpers import as_graph, float_type
from .graphmatrix import adjacency_matrix

__all__ = [
    "laplacian_matrix",
    "normalized_laplacian_matrix",
]


def row_sums(A):
    """The sum of each row, integers in INT64: a narrower type could overflow, or round if a float.

    INT64 also has room for `D - A`, which is negative where an unsigned type cannot be.
    """
    dtype = dtypes.INT64 if A.dtype.np_type.kind in "biu" else float_type(A)
    return A.reduce_rowwise(monoid.plus[dtype]).new(name="d")


def _laplacian(d, A, name):
    D = d.diag(name="D")
    return binary.minus[d.dtype](D | A, left_default=0, right_default=0).new(name=name)


def laplacian_matrix(G, nodes=None, *, weighted=True):
    """The matrix `D - A`, where the diagonal matrix `D` holds the sum of each row of `A`.

    `A` is the `adjacency_matrix` for the same arguments, so the sums are of weights, or out-degrees
    if not `weighted`, and edges to nodes that are not among `nodes` do not count. A missing entry
    is 0. The type is INT64 if the weights are integers, and otherwise FP64, or FC64 if complex.
    """
    G = as_graph(G)
    A = adjacency_matrix(G, nodes, weighted=weighted)
    return _laplacian(row_sums(A), A, "laplacian_matrix")


def normalized_laplacian_matrix(G, nodes=None, *, weighted=True):
    """The Laplacian `D - A`, each entry divided by the square roots of its two nodes' degrees.

    That is `D**-0.5 @ (D - A) @ D**-0.5`, a float Matrix in which a missing entry is 0. The row and
    column of a node whose degree is 0 are empty. The arguments are those of `laplacian_matrix`.
    """
    G = as_graph(G)
    A = adjacency_matrix(G, nodes, weighted=weighted)
    d = row_sums(A)
    # A node whose weights sum to zero or inf is left out of the scaling, which zeroes its row and
    # column; NetworkX takes its 1 / sqrt(0) as 0.
    d_invsqrt = unary.sqrt(d.select("!=", 0).new()).new(name="d_invsqrt")
    d_invsqrt << unary.minv(d_invsqrt)
    d_invsqrt << d_invsqrt.select("!=", 0)
    # Not `d_invsqrt.outer(d_invsqrt)` masked by A: that takes time quadratic in the nodes.
    D_invsqrt = d_invsqrt.diag(name="D_invsqrt")
    L = plus_times(D_invsqrt @ _laplacian(d, A, "L")).new(name="normalized_laplacian_matrix")
    L << plus_times(L @ D_invsqrt)
    return L
