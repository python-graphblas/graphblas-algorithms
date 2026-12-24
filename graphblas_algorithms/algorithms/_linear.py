"""The `x` with `x = A @ x + b`, such as what all walks in a graph bring to each node."""

import numpy as np
from graphblas import Vector, agg, binary, select, unary
from graphblas.io import to_scipy_sparse
from graphblas.semiring import plus_times
from scipy.sparse import eye_array
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, bicgstab, splu

from . import _elimination
from ._helpers import scipy_graph
from ._iteration import for_products

_SMALL = 500  # nodes: a dense matrix takes a millisecond or two
_MOST_DENSE = 10_000  # nodes: a dense matrix takes 1.6 GB and some seconds
_MOST_STEPS = 250  # of two products each
_MOST_WALKS = 1000  # products; most sums end by then if the eigenvalues are below 0.96


def solve(A, b):
    """The `x` with `x = A @ x + b` as an array, or None if it is too much work.

    `A` is a square Matrix and `b` an array. There is an answer unless 1 is an eigenvalue of `A`. If
    all eigenvalues are below 1, it is the sum of `b`, `A @ b`, `A @ A @ b` and so on. Of a small
    graph, NumPy raises LinAlgError if it finds no answer.
    """
    n = A.nrows
    if n > _SMALL:
        A = for_products(A)
        for prepare in (_by_components, _by_products, _by_factors, _by_walks):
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


@np.errstate(all="ignore")  # the numbers may grow without end, and then the check fails
def _refined(approximate, A, b):
    """The sum of `approximate(b)` and of the same for what it leaves, until only rounding is left.

    It is None if that does not come about, or `approximate` returns None.
    """
    if approximate is None:
        return None
    sizes = unary.abs(A).new()
    # What rounding may leave of the terms at a node, of which there may be many
    unit = np.finfo(float).eps * (50 + A.reduce_rowwise(agg.count).new().to_dense(0))
    x, rest = np.zeros(len(b)), b
    for _ in range(4):
        more = approximate(rest)
        if more is None or not np.isfinite(more).all():
            break
        x = x + more
        rest = b - x + multiply(A, x)
        # Each node has its own terms: heavy edges elsewhere must not hide what is wrong here. But
        # numbers far below the largest may be less exact, as the smallest floats are.
        terms = np.abs(b) + np.abs(x) + multiply(sizes, np.abs(x))
        if (np.abs(rest) <= unit * (terms + 1e-10 * terms.max())).all():
            return x
    return None


def _by_products(A):
    """It takes few if the eigenvalues of `A` are below 1, or few of them are not."""
    n = A.nrows
    H = LinearOperator((n, n), matvec=lambda x: x - multiply(A, x), dtype=float)
    anywhere = np.random.default_rng(0).random(n)

    def approximate(b):
        size = np.abs(b).max() or 1.0  # SciPy gives up on small numbers
        # It also does if no walk leads back to where `b` is not 0, unless it starts with a guess
        guess = None if b.all() else anywhere
        x, failed = bicgstab(H, b / size, x0=guess, rtol=1e-10, maxiter=_MOST_STEPS)
        return None if failed else x * size

    return approximate


def _by_components(A):
    """For graphs without cycles, or with none that many nodes share.

    From the first strongly connected component to the last, the factors have few entries that `A`
    has not: a node with an edge from a component may have one from each of its nodes.
    """
    csr = to_scipy_sparse(A)
    rows, cols = csr.nonzero()
    graph = scipy_graph(csr.indptr, csr.indices)
    _num, component = connected_components(graph, connection="strong")
    size = np.bincount(component)[component].astype(float)
    fill = size.sum() + size[cols].sum()
    if fill > min(10 * (len(size) + len(cols)), _elimination._MOST_FILL):
        return None
    # SciPy numbers them in such an order or its reverse, which is as good, but does not say so
    ahead = component[cols] - component[rows]
    if ahead.min(initial=0) < 0 < ahead.max(initial=0):
        return None
    return _factors(A, np.argsort(component, kind="stable"))


def _by_factors(A):
    """For grids, roads, trees and long, thin graphs, whatever the eigenvalues."""
    pattern = select.offdiag(unary.one[bool](A)).new()
    order = _elimination.order_that_fits(to_scipy_sparse(binary.any(pattern | pattern.T).new()))
    return None if order is None else _factors(A, order)


def _by_walks(A):
    """If the eigenvalues are below 1, the sum has an end, whatever the weights."""

    def approximate(b):
        x = walks = b
        for _ in range(_MOST_WALKS):
            walks = multiply(A, walks)
            x = x + walks
            if np.abs(walks).max() <= 1e-16 * np.abs(x).max():
                return x
        return None

    return approximate


def _factors(A, order):
    """Solve by the factors for this order of the nodes, or None if there are none.

    To keep them small, the pivots are those of the order, and not the largest. What that loses
    comes back when `_refined` solves for the rest.
    """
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
