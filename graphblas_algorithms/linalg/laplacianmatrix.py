from graphblas import binary, dtypes, monoid, unary
from graphblas.semiring import plus_times

from ..algorithms._helpers import as_graph, float_type, no_negative_weights
from .graphmatrix import adjacency_matrix

__all__ = [
    "laplacian_matrix",
    "normalized_laplacian_matrix",
]


def row_sums(A):
    """The sum of each row, for a result that is a float: integers could wrap at 2**63."""
    return A.reduce_rowwise(monoid.plus[float_type(A)]).new(name="d")


def _laplacian(d, A, name):
    D = d.diag(name="D")
    return binary.minus[d.dtype](D | A, left_default=0, right_default=0).new(name=name)


def laplacian_matrix(G, nodes=None, *, weighted=True):
    """The matrix `D - A`, where the diagonal matrix `D` holds the sum of each row of `A`.

    `A` is the `adjacency_matrix` for the same arguments, so the sums are of weights, or out-degrees
    if not `weighted`, and edges to nodes that are not among `nodes` do not count. A missing entry
    is 0. The type is INT64 if the weights are integers, and otherwise FP64, or FC64 if complex.
    Weights may be negative, but then so may eigenvalues.

    Raises OverflowError if the absolute values of the integers in a row add up to about 2**63.
    """
    G = as_graph(G, weighted=weighted)
    A = adjacency_matrix(G, nodes, weighted=weighted)
    if A.dtype.np_type.kind not in "biu":
        return _laplacian(row_sums(A), A, "laplacian_matrix")
    ends = [] if G._weight is None else G.get_properties("min_element+ max_element+")
    heaviest = max((abs(x.get(0)) for x in ends), default=1)
    if A.ncols * heaviest >= 2**63:  # or else no row can reach it
        # No entry of a row is greater than this sum, rounded by less than a thousandth of itself.
        greatest = row_sums(unary.abs[dtypes.FP64](A).new()).reduce(monoid.max).get(0)
        if greatest >= 0.999 * 2**63:
            raise OverflowError(
                f"The absolute values of the integers in one row add up to {greatest:.4g}, but the "
                "result has 64-bit integers, which end at 2**63. Convert the weights to float."
            )
    d = A.reduce_rowwise(monoid.plus[dtypes.INT64]).new(name="d")
    return _laplacian(d, A, "laplacian_matrix")


@no_negative_weights
def normalized_laplacian_matrix(G, nodes=None, *, weighted=True):
    """The Laplacian `D - A`, each entry divided by the square roots of its two nodes' degrees.

    That is `D**-0.5 @ (D - A) @ D**-0.5`, a float Matrix in which a missing entry is 0. The row and
    column of a node whose degree is 0 are empty. The arguments are those of `laplacian_matrix`, but
    ValueError is raised if a weight is negative.
    """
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
