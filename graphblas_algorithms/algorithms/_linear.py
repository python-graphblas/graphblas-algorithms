"""The `x` with `x = A @ x + b`, such as what all walks in a graph bring to each node."""

import numpy as np
from graphblas import Vector, binary, monoid, select, unary
from graphblas.io import to_scipy_sparse
from graphblas.semiring import plus_times
from scipy.sparse import eye_array
from scipy.sparse.linalg import LinearOperator, bicgstab, splu

from . import _elimination
from ._iteration import for_products

_SMALL = 500  # nodes: a dense matrix takes a millisecond or two
_MOST_DENSE = 10_000  # nodes: a dense matrix takes 1.6 GB and some seconds
_MOST_STEPS = 250  # of two products each


def solve(A, b):
    """The `x` with `x = A @ x + b` as an array, or None if it is too much work.

    `A` is a square Matrix and `b` an array. There is an answer unless 1 is an eigenvalue of `A`. If
    all eigenvalues are below 1, it is the sum of `b`, `A @ b`, `A @ A @ b` and so on. Of a small
    graph, NumPy raises LinAlgError if it finds no answer.
    """
    n = A.nrows
    if n > _SMALL:
        A = for_products(A)
        for prepare in (_by_products, _by_factors):
            x = _refined(prepare(A), A, b)
            if x is not None:
                return x
        if n > _MOST_DENSE:
            return None
    H = -A.to_dense(0, float)
    H[np.diag_indices(n)] += 1
    return np.linalg.solve(H, b)


def multiply(A, x):
    return plus_times(A @ Vector.from_dense(x)).new().to_dense(0, float)


def _refined(approximate, A, b):
    """The sum of `approximate(b)` and of the same for what it leaves, until only rounding is left.

    It is None if that does not come about, or `approximate` returns None.
    """
    if approximate is None:
        return None
    rows = unary.abs(A).new().reduce_rowwise(monoid.plus).new()
    largest = 1 + rows.reduce(monoid.max).get(0)
    x, rest = np.zeros(len(b)), b
    for _ in range(4):
        more = approximate(rest)
        if more is None:
            break
        x = x + more
        rest = b - x + multiply(A, x)
        if np.abs(rest).max() <= 1e-14 * (np.abs(b).max() + largest * np.abs(x).max()):
            return x
    return None


def _by_products(A):
    """It takes few if the eigenvalues of `A` are below 1, or few of them are not."""
    n = A.nrows
    H = LinearOperator((n, n), matvec=lambda x: x - multiply(A, x), dtype=float)

    def approximate(b):
        size = np.abs(b).max()  # SciPy gives up on small numbers
        x, failed = bicgstab(H, b / size, rtol=1e-10, maxiter=_MOST_STEPS)
        return None if failed else x * size

    return approximate


def _by_factors(A):
    """For grids, roads, trees and long, thin graphs, whatever the eigenvalues.

    To keep the factors small, the pivots are those of the order, and not the largest. What that
    loses comes back when `_refined` solves for the rest.
    """
    pattern = select.offdiag(unary.one[bool](A)).new()
    order = _elimination.order_that_fits(to_scipy_sparse(binary.any(pattern | pattern.T).new()))
    if order is None:
        return None
    H = (eye_array(A.nrows, format="csr") - to_scipy_sparse(A))[order][:, order].tocsc()
    options = {"SymmetricMode": True}
    try:
        factors = splu(H, permc_spec="NATURAL", diag_pivot_thresh=0, options=options)
    except (RuntimeError, MemoryError):  # a pivot is 0, or there is too little memory
        return None

    def approximate(b):
        x = np.empty(len(b))
        x[order] = factors.solve(b[order])
        return x

    return approximate
