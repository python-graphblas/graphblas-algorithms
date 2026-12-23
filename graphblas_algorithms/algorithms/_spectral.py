"""The smallest eigenvalues of a graph's normalized Laplacian, and a check that none was missed.

The matrix is `I - S`, where `S = D**-0.5 @ A @ D**-0.5` and `D` has the sums of the rows of `A`.
Its eigenvalues are from 0 to 2. For a connected graph only one is 0, and its vector is known.
"""

from math import acosh, ceil, inf, log

import numpy as np
from graphblas import Matrix, Vector, binary, unary
from graphblas.semiring import plus_times

from ._helpers import new_sparse

# Vectors to work on beyond those asked for, which make the others converge faster.
_EXTRA = 4
# What rounding may leave of an error of 0.
_ROUNDING = 1e-14
# The check overlooks a missed vector with this probability,
_CHANCE = 1e-9
# from this many random vectors. From one, it would take more than twice as many steps.
_PROBES = 4


def smoothest(S, zero, k, tol, max_iter, rng):
    """The `k` smallest eigenvalues after the 0 of the vector `zero`, and their vectors.

    Also returns whether they are right: each vector solves its equation to within `tol` times its
    value, and there is no other below 0.9 times the last value. The vectors are the columns of an
    array and have length 1. A step is a product with `S`, and there are at most `max_iter`.
    """
    n = S.nrows
    zero = zero[:, None]
    X = _orthonormal(rng.standard_normal((n, min(k + _EXTRA, n - 1))), zero)
    steps = 0
    excess = inf
    past = False
    while True:
        SX = _product(S, X)
        steps += 1
        values, turn = np.linalg.eigh(X.T @ (X - SX))
        values = np.maximum(values, 0)
        X = X @ turn
        errors = np.linalg.norm(X - SX @ turn - X * values, axis=0)
        answer = values[:k], X[:, :k]
        # The true values are not above these, so no check will take fewer steps than this one.
        if steps + _check_degree(n, min(values[-1], 1.9), 0) > max_iter:
            return *answer, False

        error = np.sqrt(np.cumsum(errors**2))
        small = max(0.05 * values[k - 1], _ROUNDING)
        allowed = np.maximum(tol * values[:k], _ROUNDING)
        before, excess = excess, max(error[k - 1] / small, (errors[:k] / allowed).max())
        if excess > 1:
            top = values[-1]
            # With little gained, the value may be there more often than `X` has room for. Then get
            # past it. Not twice in a row, as it is slow if there are others just above.
            past = excess > before / 2 and not past
            if past:
                top = max(top, 1.1 * values[k - 1])
            top = min(top, 1.9)
            degree = min(
                # As many as should do
                log(10 * excess) / max(_growth(top, values[k - 1]), 1e-9),
                # More would leave too little of all but the smallest
                14 / max(_growth(top, values[0]), 1e-9),
                30 / _growth(top, 0),
            )
            degree = min(ceil(degree), max_iter - steps)
            X = _chebyshev(S, X, top, degree, zero)
            steps += degree
            if degree > 1000:
                # So many steps leave more rounding than `tol` may allow, mostly at values far above
                # `top`. A few steps take it off.
                top **= 0.5
                degree = ceil(7 / _growth(top, 0))
                X = _chebyshev(S, X, top, degree, zero)
                steps += degree
        else:
            # Take out the vectors found, and see whether anything below `least` is left. If not,
            # `I - S` differs by at most `error` from a matrix that has just the values found and
            # others above `least`, and no eigenvalue differs by more than that (Weyl). So the
            # eigenvalues below 0.9 times the last are, in order, those found below `least`.
            # Taking out more than `k` leaves a wider gap from `least` to `top`, so fewer steps.
            num = min(int((error <= small).sum()), len(values) - 1)
            least = 0.9 * values[k - 1] + error[num - 1]
            top = min(max(0.99 * values[num], 1.05 * least), 1.9)
            degree = _check_degree(n, top, least)
            if steps + degree > max_iter:
                return *answer, False
            found = np.hstack([zero, X[:, :num]])
            Y = _without(rng.standard_normal((n, _PROBES)), found)
            Y = _chebyshev(S, Y, top, degree, found)
            steps += degree
            lengths = np.linalg.norm(Y, axis=0)
            if lengths.max() < _limit(n):
                return *answer, True
            X[:, -1] = Y[:, lengths.argmax()]  # mostly what was missed
        X = _orthonormal(X, zero)


def _limit(n):
    """No random vector is as long, and so neither is what the check makes of it if all is well."""
    return 10 * n**0.5


def _check_degree(n, top, least):
    """The degree of the polynomial for which a vector missed below `least` exceeds `_limit`.

    A random vector has a part along the missed one, normally distributed. The probability that it
    is below `x` in size is at most `0.8 * x`, and it must be for each of the random vectors.
    """
    part = _CHANCE ** (1 / _PROBES) / 0.8
    return ceil(acosh(_limit(n) / part) / max(_growth(top, least), 1e-9))


def _growth(top, value):
    """The factor by which each degree grows the part of an eigenvalue below `top`, as a log."""
    return acosh(max((2 + top - 2 * value) / (2 - top), 1))


def _chebyshev(S, X, top, degree, found):
    """The Chebyshev polynomial of this degree of `I - S`, times `X`, without `found`.

    From `top` to 2 it is within 1, and below `top` no polynomial that is grows faster.
    """
    M = new_sparse(binary.times(4 / (2 - top), S))
    M(binary.plus) << Vector.from_scalar(2 * top / (2 - top), S.nrows, float).diag()
    # Rounding brings `found` back, which grows faster than all else. Take it out in time.
    often = max(int(3 / _growth(top, 0)), 1)
    before, X = Matrix.from_dense(X), Matrix.from_dense(_product(M, X) / 2)
    for step in range(1, degree + 1):
        if step % often == 0 or step == degree:
            before, X = (Matrix.from_dense(_without(Y.to_dense(), found)) for Y in (before, X))
        if step < degree:
            before << unary.ainv(before)
            before(binary.plus) << plus_times(M @ X)  # faster than to make a new one
            before, X = X, before
    return X.to_dense()


def _without(X, found):
    X -= found @ (found.T @ X)
    return X


def _orthonormal(X, found):
    for _ in range(2):
        X = np.linalg.qr(_without(X, found))[0]
    return X


def _product(S, X):
    return plus_times(S @ Matrix.from_dense(X)).new().to_dense()
