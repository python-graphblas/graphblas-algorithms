import math

import numpy as np
from graphblas import Matrix, agg, dtypes, monoid, semiring, unary

__all__ = ["number_of_walks"]

# Integers below this, and sums of them that stay below it, are exact in FP64.
_EXACT = 2**53
_UNIT_ROUNDOFF = 2.0**-53


def number_of_walks(G, walk_length, *, method=None):
    """The number of walks of `walk_length` edges from each node to each, as a dense array.

    Rows and columns are in node id order. Each edge counts once whatever its value, and so
    does a self-loop. The counts are exact integers, in int64 below 2**53 and in uint64 above,
    and OverflowError is raised where one could reach 2**64. On a graph with no edges they are
    floats, as NetworkX's adjacency matrix of such a graph is float64.
    """
    A = G._A
    n = A.nrows
    if A.nvals == 0:
        return np.eye(n) if walk_length == 0 else np.zeros((n, n))
    X, exact = _power(A, walk_length, dtypes.FP64, method)
    if exact:
        return X.to_dense(fill_value=0).astype(np.int64)
    # A count passed 2**53, so these are estimates.
    largest = X.reduce_scalar(monoid.max).get(0)
    if not _largest_count_bound(largest, n, walk_length) < 2**64:
        raise OverflowError(
            f"the number of walks of length {walk_length} could reach 2**64 (the largest is "
            f"about {largest:.4g}), which 64-bit integers cannot hold"
        )
    # uint64 arithmetic wraps modulo 2**64 even where a product on the way does not fit, so
    # every count below 2**64 comes out exact.
    X, _ = _power(A, walk_length, dtypes.UINT64, method)
    return X.to_dense(fill_value=0)


def _largest_count_bound(largest, n, walk_length):
    """An upper bound on the largest count, from the largest float estimate of the counts.

    Every term is positive, so each dot product of at most n terms is within a factor
    1 + gamma of its exact value, and a count made of `walk_length` products in a row within
    (1 + gamma)**walk_length. That error is clipped at e - 1, which says nothing anyway, so a
    huge length cannot overflow it. Past 1/3 the bound is inf: below, it is within a factor
    of 2, so a count below 2**63 (which NetworkX's int64 holds) is never taken for 2**64.
    """
    gamma = n * _UNIT_ROUNDOFF / (1 - n * _UNIT_ROUNDOFF)
    error = math.expm1(min(1.0, min(walk_length, 2**53) * math.log1p(gamma)))
    return largest / (1 - error) if error < 1 / 3 else math.inf


def _power(A, k, dtype, method=None):
    """`A**k` in `dtype`, each of `A`'s entries taken as 1, and whether it is exact in FP64.

    Exact means no entry of any product on the way reached 2**53. The power is built up
    through the leading bits of `k`: from `A**j` to `A**(k >> s)`, by one squaring (and a
    step) or by single-edge steps, whichever needs fewer multiplications. A squaring costs
    the sum over nodes of (entries in its column) times (entries in its row), a step the
    same with A's row instead: squaring wins on a cycle or a path, where the counts stay
    sparse, and steps win once the counts fill in. `method` forces "squares" or "edges".
    """
    n = A.nrows
    if k == 0:
        ids = np.arange(n)
        return Matrix.from_coo(ids, ids, 1, dtype=dtype, nrows=n, ncols=n), True
    X = unary.one[dtype](A).new()
    times_A = semiring.plus_first[dtype]  # A's values are not read
    square = semiring.plus_times[dtype]
    rows_A = _entries(A, rows=True)
    exact = True
    j = 1
    for shift in range(k.bit_length() - 2, -1, -1):
        target = k >> shift
        if X.nvals == 0:
            break  # no walk of this length, so none longer
        # Capped: no squaring costs as much as 2**53 steps, and a huge length is past floats.
        steps = min(target - j, 2**53)
        if method == "squares" or (
            method is None
            and (cols := _entries(X, rows=False)) @ _entries(X, rows=True)
            <= steps * (cols @ rows_A)
        ):
            X = X.mxm(X, square).new()
            j *= 2
            exact = exact and _below_exact(X, dtype)
        while j < target and X.nvals:
            X = X.mxm(A, times_A).new()
            j += 1
            exact = exact and _below_exact(X, dtype)
    return X, exact


def _entries(X, *, rows):
    counts = X.reduce_rowwise(agg.count) if rows else X.reduce_columnwise(agg.count)
    return counts.new().to_dense(fill_value=0).astype(np.float64)


def _below_exact(X, dtype):
    return dtype != dtypes.FP64 or X.reduce_scalar(monoid.max).get(0) < _EXACT
