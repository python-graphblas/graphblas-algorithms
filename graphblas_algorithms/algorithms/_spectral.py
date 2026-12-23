"""The smallest eigenvalues of a graph's Laplacian, and a check that none was missed.

All of it works on a matrix `I - S` with no eigenvalue above 2. For the normalized Laplacian,
`S = D**-0.5 @ A @ D**-0.5`, where `D` has the sums of the rows of `A`. The eigenvalues are from 0
to 2, and for a connected graph only one is 0, whose vector is known.
"""

from math import acosh, ceil, inf, log

import numpy as np
from graphblas import Matrix, Vector, binary, monoid, select, unary
from graphblas.semiring import plus_times

from ._helpers import new_sparse, not_connected
from .components import is_connected
from .exceptions import ConvergenceFailure, NoPath

# Up to this many nodes, all eigenvalues of the dense matrix take milliseconds.
SMALL = 300
# Vectors to work on beyond those asked for, which make the others converge faster.
_EXTRA = 4
# The check overlooks a missed vector with this probability,
_CHANCE = 1e-9
# from this many random vectors. From one, it would take more than twice as many steps.
_PROBES = 4


def usable_weights(A):
    """`A` as floats of at most 1, without entries that are 0, and what to multiply them by."""
    A = A.dup(float)
    if not unary.isfinite(A).reduce_scalar(monoid.land).get(True):
        raise ValueError("The weights must be finite")
    if A.reduce_scalar(monoid.min).get(0) < 0:
        raise ValueError("The weights must not be negative")
    greatest = A.reduce_scalar(monoid.max).get(0) or 1.0
    A << A / greatest  # so that no sum is infinite
    A << select.valuegt(A, 0)
    return A, greatest


def in_parts(G):
    """The error to raise if `G` is not connected by what `usable_weights` leaves."""
    if is_connected(G):
        return NoPath("An edge of weight 0 counts as none, and the others leave separate parts")
    return not_connected(G)


def smallest(A, k, tol, max_iter, seed, *, normalized=True):
    """The `k` smallest eigenvalues after the 0 of a connected graph's Laplacian, as `smoothest`.

    `A` is from `usable_weights`. If not `normalized`, `k` must be 1 and `A` have no diagonal.
    """
    n = A.nrows
    d = A.reduce_rowwise(monoid.plus).new().to_dense()
    zero = np.sqrt(d / d.sum()) if normalized else np.full(n, n**-0.5)
    small = n <= SMALL or 3 * k > n
    if normalized or not small:
        scale = Vector.from_dense(d**-0.5).diag()
        S = plus_times(plus_times(scale @ A).new() @ scale).new()
    if small:
        L = np.eye(n) - S.to_dense(0) if normalized else np.diag(d) - A.to_dense(0)
        # Making the eigenvalue 0 larger than all others takes it out of the way
        L += (3 if normalized else 3 * d.max()) * np.outer(zero, zero)
        values, X = np.linalg.eigh(L)
        return np.maximum(values[:k], 0), X[:, :k], True
    rng = np.random.default_rng(seed)
    if normalized:
        return smoothest(S, zero, k, tol, max_iter, rng)
    value, x, done = second_smallest(A, S, d, tol, max_iter, rng)
    return np.array([value]), x[:, None], done


def not_in_time(max_iter, result, *, several=False):
    hint = "Long paths bring the values near 0, and then it takes more: raise max_iter"
    if several:
        hint += ". If many values are the same, a larger k takes fewer"
    return ConvergenceFailure(max_iter, result=result, hint=hint)


def smoothest(S, zero, k, tol, max_iter, rng):
    """The `k` smallest eigenvalues after the 0 of the vector `zero`, and their vectors.

    Also returns whether they are right: each vector solves its equation to within `tol` times its
    value, and there is no other below 0.9 times the last value. The vectors are the columns of an
    array and have length 1. A step is a product with `S`, and there are at most `max_iter`.
    """
    n = S.nrows
    zero = zero[:, None]
    search = _Search(n, max_iter, rng)
    X = rng.standard_normal((n, min(k + _EXTRA, n - 1)))
    while True:
        X = _orthonormal(X, zero)
        values, X, errors = _rotate(X, search.product(S, X))
        values = np.maximum(values, 0)
        excess = (errors[:k] / np.maximum(tol * values[:k], search.rounding)).max()
        try:
            missed = search.look(S, X, values, errors, k - 1, 0.1 * values[k - 1], excess, 0, zero)
        except _NotInTime:
            return values[:k], X[:, :k], False
        if missed is None:
            return values[:k], X[:, :k], True
        X = missed


def second_smallest(A, S, d, tol, max_iter, rng):
    """The smallest eigenvalue after the 0 of the plain Laplacian `D - A`, and its vector.

    Also returns whether they are right, in the sense of `smoothest`.

    `D - A` has an eigenvalue above the greatest degree, so with a hub it takes many steps to tell
    the small ones apart. But it has as many below a number `t` as `D**-0.5 @ (D - A - t * I) @
    D**-0.5` has below 0 (Sylvester's law of inertia). That matrix is `I - (S + t / D)`, and has
    none above 2. If `t` is the value looked for, one is below 0 and the next is 0. So take the best
    value known for `t`, and find those two.
    """
    n = len(d)
    ones = np.sqrt(d / n)
    dense = _densest(A, d)
    search = _Search(n, max_iter, rng)
    X = rng.standard_normal((n, 2 + _EXTRA))
    while True:
        X = _orthonormal(np.column_stack([ones, X]))
        SX = search.product(S, X)
        t, y, error = _least_ratio(X, SX, d, ones)
        T = S.dup()
        T(binary.plus) << Vector.from_dense(t / d).diag()
        values, X, errors = _rotate(X, SX + X * (t / d)[:, None])
        values, X, errors = values[:-1], X[:, :-1], errors[:-1]
        # If two eigenvalues of `D - A` are below `0.9 * t`, so are two of `I - T` below `-gap`. For
        # any `x` of length 1 in the space of their vectors, `x @ (D - A) @ x < 0.9 * t`. That makes
        # `x @ D @ x` at most `most`: `_densest` counts each edge for an end `i`, and for the other
        # `x[j]**2 <= (1 + c) * (x[i] - x[j])**2 + (1 + 1 / c) * x[i]**2`, for any `c > 0`.
        most = min(dense + (t**0.5 + dense**0.5) ** 2, d.max())
        gap = 0.1 * t / most
        excess = max(
            error / max(tol * t / (y @ y), search.rounding),
            # The second value is 0, unless there is a better `t`
            -values[1] / max(0.01 * gap, search.rounding),
        )
        x = y / np.sqrt(d)
        try:
            missed = search.look(T, X, values, errors, 1, gap, excess, values[0])
        except _NotInTime:
            return t, x, False
        if missed is None:
            return t, x, True
        X = missed


def _densest(A, d):
    """The most weight that any node has in edges to nodes whose degree is no lower than its own.

    A hub has few of those. This is at most the greatest degree, and often far less.
    """
    rows, cols, weights = A.to_coo()
    keep = d[rows] <= d[cols]
    return np.bincount(rows[keep].astype(np.int64), weights[keep]).max()


def _least_ratio(X, SX, d, ones):
    """The least `y @ (I - S) @ y / (y / d @ y)` in the span of `X`, for `y / d @ ones == 0`.

    With `y = D**0.5 @ x` it is `x @ (D - A) @ x / (x @ x)`, where `x` sums to 0. Also returns that
    `y`, with `x` of length 1, and how far it is from solving its equation. `ones` is in the span.
    """
    Y = X - SX
    part = ones / d @ X
    size, basis = np.linalg.eigh(X.T @ (X / d[:, None]) - np.outer(part, part))
    basis = basis[:, 1:] / np.sqrt(size[1:])  # the first is `ones`, of which nothing is left
    best = basis @ np.linalg.eigh(basis.T @ (X.T @ Y) @ basis)[1][:, 0]
    y = X @ best - ones * (part @ best)
    Y = Y @ best
    length = np.sqrt(y / d @ y)
    y /= length
    Y /= length
    t = max(y @ Y, 0)
    return t, y, np.linalg.norm(Y - t * y / d) / np.linalg.norm(y)


def _rotate(X, SX):
    """The eigenvalues of `I - S` in the span of `X`, their vectors, and how far off those are."""
    values, turn = np.linalg.eigh(X.T @ (X - SX))
    X = X @ turn
    return values, X, np.linalg.norm(X - SX @ turn - X * values, axis=0)


class _NotInTime(Exception):
    """`max_iter` steps are not enough."""


class _Search:
    """What to do next for the smallest eigenvalues of `I - S`, and how many steps that took."""

    def __init__(self, n, max_iter, rng):
        self.n = n
        self.max_iter = max_iter
        self.rng = rng
        self.steps = 0
        self.rounding = 1e-14  # what may be left of an error of 0
        self._excess = inf
        self._past = False

    def product(self, S, X):
        self.steps += 1
        return _product(S, X)

    def look(self, S, X, values, errors, last, gap, excess, lowest, zero=None):
        """None if no eigenvalue below `values[last] - gap` was missed, or else a better `X`.

        `X` has the vectors for `values`, off by `errors`, and `excess` is how many times too much
        that is. `zero` has vectors to keep out of `X`. No eigenvalue but theirs is below `lowest`.
        """
        n = self.n
        gap = max(gap, 2 * self.rounding)
        error = np.sqrt(np.cumsum(errors**2))
        excess = max(excess, error[last] / (gap / 2))
        self._check_time(_check_degree(n, min(values[-1], 1.9), lowest))
        if excess > 1:
            return self._improve(S, X, values, last, gap, excess, lowest, zero)

        # Take out the vectors found, and see whether anything below `least` is left. If not,
        # `I - S` differs by at most `error` from a matrix that has just the values found and others
        # above `least`, and no eigenvalue differs by more than that (Weyl). So the eigenvalues
        # below `values[last] - gap` are, in order, those found below `least`. Taking out more than
        # up to `last` leaves a wider gap from `least` to `top`, so fewer steps.
        num = min(int((error <= gap / 2).sum()), len(values) - 1)
        least = values[last] - gap + error[num - 1]
        top = min(max(values[num] - max(gap / 10, errors[num]), least + gap / 2), 1.9)
        degree = _check_degree(n, top, least)
        self._check_time(degree)
        found = X[:, :num] if zero is None else np.hstack([zero, X[:, :num]])
        Y = _without(self.rng.standard_normal((n, _PROBES)), found)
        Y = self._chebyshev(S, Y, top, degree, lowest, found)
        lengths = np.linalg.norm(Y, axis=0)
        if lengths.max() < _limit(n):
            return None
        X[:, -1] = Y[:, lengths.argmax()]  # mostly what was missed
        return X

    def _improve(self, S, X, values, last, gap, excess, lowest, zero):
        """Shrink all that is above the largest value, against the rest."""
        # With little gained, the value may be there more often than `X` has room for. Then get past
        # it. Not twice in a row, as it is slow if there are others just above.
        self._past = excess > self._excess / 2 and not self._past
        self._excess = excess
        top = max(values[-1], values[last] + gap) if self._past else values[-1]
        top = min(top, 1.9)
        degree = min(
            # As many as should do
            log(10 * excess) / _growth(top, values[last]),
            # More would leave too little of all but the smallest
            14 / _growth(top, values[0]),
            30 / _growth(top, lowest),
        )
        degree = min(ceil(degree), self.max_iter - self.steps)
        X = self._chebyshev(S, X, top, degree, lowest, zero)
        if degree > 1000:
            # So many steps leave more rounding than `tol` may allow, mostly at values far above
            # `top`. A few steps take it off.
            top = max(top, 0) ** 0.5
            degree = ceil(7 / _growth(top, lowest))
            X = self._chebyshev(S, X, top, degree, lowest, zero)
        self.rounding = 1e-14 + 2e-16 * degree
        return X

    def _check_time(self, steps):
        if self.steps + steps > self.max_iter:
            raise _NotInTime

    def _chebyshev(self, S, X, top, degree, lowest, found):
        self.steps += degree
        return _chebyshev(S, X, top, degree, lowest, found)


def _limit(n):
    """No random vector is as long, and so neither is what the check makes of it if all is well."""
    return 10 * n**0.5


def _check_degree(n, top, least):
    """The degree of the polynomial for which a vector missed below `least` exceeds `_limit`.

    A random vector has a part along the missed one, normally distributed. The probability that it
    is below `x` in size is at most `0.8 * x`, and it must be for each of the random vectors.
    """
    part = _CHANCE ** (1 / _PROBES) / 0.8
    return ceil(acosh(_limit(n) / part) / _growth(top, least))


def _growth(top, value):
    """The factor by which each degree grows the part of an eigenvalue below `top`, as a log.

    It is not quite 0 for one that is not below, to divide by.
    """
    return max(acosh(max((2 + top - 2 * value) / (2 - top), 1)), 1e-9)


def _chebyshev(S, X, top, degree, lowest, found):
    """The Chebyshev polynomial of this degree of `I - S`, times `X`, without `found`.

    From `top` to 2 it is within 1, and below `top` no polynomial that is grows faster.
    """
    M = new_sparse(binary.times(4 / (2 - top), S))
    M(binary.plus) << Vector.from_scalar(2 * top / (2 - top), S.nrows, float).diag()
    # Rounding brings `found` back, which grows faster than all else. Take it out in time.
    often = max(int(3 / _growth(top, lowest)), 1)
    before, X = Matrix.from_dense(X), Matrix.from_dense(_product(M, X) / 2)
    for step in range(1, degree + 1):
        if found is not None and (step % often == 0 or step == degree):
            before, X = (_without(Y.to_dense(), found) for Y in (before, X))
            if (size := np.abs(X).max()) > 1e50:  # It is enough to see that it grew
                before *= 1e50 / size
                X *= 1e50 / size
            before, X = Matrix.from_dense(before), Matrix.from_dense(X)
        if step < degree:
            before << unary.ainv(before)
            before(binary.plus) << plus_times(M @ X)  # faster than to make a new one
            before, X = X, before
    return X.to_dense()


def _without(X, found):
    X -= found @ (found.T @ X)
    return X


def _orthonormal(X, found=None):
    for _ in range(2):
        X = np.linalg.qr(X if found is None else _without(X, found))[0]
    return X


def _product(S, X):
    return plus_times(S @ Matrix.from_dense(X)).new().to_dense()
