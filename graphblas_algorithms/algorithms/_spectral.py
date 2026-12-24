"""The smallest eigenvalues of a graph's Laplacian, and a check that none was missed.

All of it works on a matrix `I - S` with no eigenvalue above 2. For the normalized Laplacian,
`S = D**-0.5 @ A @ D**-0.5`, where `D` has the sums of the rows of `A`. The eigenvalues are from 0
to 2, and for a connected graph only one is 0, whose vector is known.

The steps needed grow as one over the square root of the value, relative to those above it. Where
that is more than it takes to factorize the Laplacian, `S` is made from its inverse.
"""

from functools import cached_property
from math import acosh, ceil, inf, isnan, log
from operator import index

import numpy as np
from graphblas import Matrix, Vector, binary, monoid, select, unary
from graphblas.semiring import plus_times
from scipy.sparse import csr_array, diags_array

from ._chunks import check_dense
from ._elimination import Factors
from ._helpers import new_sparse
from .components import is_connected
from .exceptions import NoPath
from .shortest_paths._lengths import not_connected

# Up to this many nodes, all eigenvalues of the dense matrix take milliseconds.
SMALL = 300
# Up to this many they take a second or so, which is better than no answer.
_AFFORDABLE = 2000
# Vectors to work on beyond those asked for, which make the others converge faster.
_EXTRA = 4
# The most vectors, and the most numbers in them. The time for a step grows with the first, and
# with its square between the steps.
_MOST_VECTORS, _MOST_NUMBERS = 128, 2**25
# The check overlooks a missed vector with this probability,
_CHANCE = 1e-9
# from this many random vectors. From one, it would take more than twice as many steps.
_PROBES = 4
# Up to so many steps, products take less even if the factors are small.
_FEW = 200
# Relative to the greatest degree. Rounding in a sum hides some digits of a smaller eigenvalue.
_TINY = 1e-6
# Numbers in a part of a matrix with a row for each edge and a column for each vector.
_AT_ONCE = 2**22
# It mostly takes 10 to 40 solutions of an equation, and thousands if many values are very close.
_MOST_SOLUTIONS = 10_000


def usable_weights(A):
    """`A` as floats of at most 1, without entries that are 0, and what to multiply them by.

    `A` must have no negative entry.
    """
    A = A.dup(float)
    if not unary.isfinite(A).reduce_scalar(monoid.land).get(True):
        raise ValueError("The weights must be finite")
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
    """The `k` smallest eigenvalues after the 0 of a connected graph's Laplacian, and their vectors.

    Also returns None if they are right: each vector solves its equation to within `tol` times its
    value, and there is no other below 0.9 times the last value. If not, it returns what to do. The
    vectors are the columns of an array and have length 1. There are at most `max_iter` products
    with the matrix.

    `A` is from `usable_weights`. If not `normalized`, `k` must be 1 and `A` have no diagonal.
    """
    if isnan(tol):  # no error is above it, so anything would do
        raise ValueError("tol must not be NaN")
    max_iter = index(max_iter)
    n = A.nrows
    d = A.reduce_rowwise(monoid.plus).new().to_dense()
    zero = np.sqrt(d / d.sum()) if normalized else np.full(n, n**-0.5)
    H = _Laplacian(A, d, normalized)
    scale = Vector.from_dense(d**-0.5).diag()
    S = plus_times(plus_times(scale @ A).new() @ scale).new()
    if n > SMALL and 3 * k <= n:
        try:
            values, X, trouble = _by_iterations(H, S, zero, k, tol, max_iter, seed)
        except ValueError:  # from `check_size`
            if n > _AFFORDABLE:
                raise
        else:
            if not trouble or n > _AFFORDABLE:
                num = (values < _TINY * H.diagonal.max()).sum()
                if num > 0:
                    values[:num], X[:, :num] = H.by_edges(X[:, :num])
                return values, X, trouble
    check_dense(n, n)
    L = np.eye(n) - S.to_dense(0) if normalized else np.diag(d) - A.to_dense(0)
    # Making the eigenvalue 0 larger than all others takes it out of the way
    L += (3 if normalized else 3 * d.max()) * np.outer(zero, zero)
    values, X = np.linalg.eigh(L)
    if values[0] < _TINY * H.diagonal.max():
        # Rounding in `L` mixes the vectors, most of all those with nearly the same value. So find
        # the values again in the span of all tiny ones and some more. Of a vector outside, with
        # the value `v`, those have a part of about `rounding / v`, which adds `rounding**2 / v`.
        num = min((values < _TINY * H.diagonal.max()).sum() + 50, n - 1)
        others = max(values[num], 0)
        values[:num], X[:, :num] = H.by_edges(X[:, :num])
        H.check_size(np.sqrt(values[0] * others), dense=True)
        values = np.maximum.accumulate(values)  # equal ones may differ by rounding now
    return values[:k], X[:, :k], None


def _by_iterations(H, S, zero, k, tol, max_iter, seed):
    """`smallest` by products with `S`, or by solving equations if that takes less."""
    rng = np.random.default_rng(seed)
    search = _Search(len(zero), max_iter, rng, H)

    def by_products():
        if H.normalized:
            return smoothest(H, S, zero, k, tol, search)
        return second_smallest(H, S, tol, search)

    result = by_products()
    if result[2] and H.takes_less(inf):
        if H.factors.make():
            result = _by_solving(H, zero, k, tol, _Search(len(zero), _MOST_SOLUTIONS, rng))
        if result[2] and len(zero) > _AFFORDABLE:
            # It cannot tell values apart that differ by too many orders of magnitude
            search = _Search(len(zero), max_iter - search.steps, rng)
            result = by_products()
    return result


def smoothest(H, S, zero, k, tol, search):
    """`smallest` for the normalized Laplacian `H = I - S`, by products with `S`."""
    zero = zero[:, None]
    X = search.random(k + _EXTRA)
    S = _Products(S)
    while True:
        X = _orthonormal(X, zero)
        values, X, errors = _rotate(X, X - search.product(S, X))
        H.check_size(values[0])
        excess = (errors[:k] / np.maximum(tol * values[:k], H.rounding + search.rounding)).max()
        gap = 0.1 * values[k - 1]
        try:
            missed = search.look(S, X, values, errors, k - 1, gap, excess, 0, zero)
        except _GaveUp as exc:
            return values[:k], X[:, :k], str(exc)
        if missed is None:
            return values[:k], X[:, :k], None
        X = missed


def second_smallest(H, S, tol, search):
    """`smallest` for the plain Laplacian `H = D - A` and `k = 1`, by products with `S`.

    `D - A` has an eigenvalue above the greatest degree, so with a hub it takes many steps to tell
    the small ones apart. But it has as many below a number `t` as `D**-0.5 @ (D - A - t * I) @
    D**-0.5` has below 0 (Sylvester's law of inertia). That matrix is `I - (S + t / D)`, and has
    none above 2. If `t` is the value looked for, one is below 0 and the next is 0. So take the best
    value known for `t`, and find those two.
    """
    d = H.d
    ones = np.sqrt(d / len(d))
    X = search.random(2 + _EXTRA)
    products = _Products(S)
    while True:
        X = _orthonormal(np.column_stack([ones, X]))
        Y = X - search.product(products, X)
        t, y, error = _least_ratio(X, Y, d, ones)
        T = S.dup()
        T(binary.plus) << Vector.from_dense(t / d).diag()
        values, X, errors = _rotate(X, Y - X * (t / d)[:, None])
        values, X, errors = values[:-1], X[:, :-1], errors[:-1]
        H.check_size(t)
        # If two eigenvalues of `D - A` are below `0.9 * t`, so are two of `I - T` below `-gap`: for
        # any `x` of length 1 in the space of their vectors, `x @ (D - A) @ x < 0.9 * t`
        gap = 0.1 * t / H.greatest(t)
        excess = max(
            error / max(tol * t / (y @ y), H.rounding + search.rounding),
            # The second value is 0, unless there is a better `t`
            -values[1] / max(0.01 * gap, H.rounding + search.rounding),
        )
        gap = max(gap + values[1], 0.01 * gap)  # as `look` counts it from that value
        x = (y / np.sqrt(d))[:, None]
        try:
            missed = search.look(_Products(T), X, values, errors, 1, gap, excess, values[0])
        except _GaveUp as exc:
            return np.array([t]), x, str(exc)
        if missed is None:
            return np.array([t]), x, None
        X = missed


def _by_solving(H, zero, k, tol, search):
    """`smallest` by steps that solve an equation with the Laplacian `H`, in place of products.

    With `P` to take out `zero` and any `r`, `2 * r * P @ H**-1 @ P - I` serves as `S`: where `H`
    has the eigenvalue `v`, `I - S` has `2 - 2 * r / v`, and 2 for `zero`. The order is the same,
    and with the last value looked for as `r`, that one becomes 0, however small it was.
    """
    zero = zero[:, None]
    X = search.random(k + _EXTRA)
    while True:
        X = _orthonormal(X, zero)
        # Not turned by `H`: to make up for the rounding of a solution, that adds a little of the
        # vectors beyond `k`, which may be far from right
        S = _Solutions(H, zero, 1)
        values, X, errors = _rotate(X, X - search.product(S, X))
        x = X[:, :k]
        Hx = H.matrix @ x
        found = (x * Hx).sum(axis=0)
        H.check_size(found.min())
        sizes = H.diagonal @ x**2
        off = np.linalg.norm((Hx - x * found).T * H.diagonal**-0.5, axis=1) * np.sqrt(sizes)
        excess = (off / np.maximum(tol * found, (H.rounding + search.rounding) * sizes)).max()
        S.r = r = found[-1]
        values, errors = 2 - r * (2 - values), r * errors
        # Not above 0 if the last value is still so far off that the true one is below 0.9 times it
        gap = max(values[k - 1] - S.value(0.9 * r), 1e-9)
        excess = max(excess, (S.value(r) - S.value(0.9 * r)) / 2 / gap)
        # By `S`, two that are nearly the same may come the other way round
        order = np.argsort(found)
        x, found = x[:, order], found[order]
        try:
            missed = search.look(S, X, values, errors, k - 1, gap, excess, values[0])
        except _GaveUp as exc:
            return found, x, str(exc)
        if missed is None:
            return found, x, None
        X = missed


def _least_ratio(X, Y, d, ones):
    """The least `y @ (I - S) @ y / (y / d @ y)` in the span of `X`, for `y / d @ ones == 0`.

    With `y = D**0.5 @ x` it is `x @ (D - A) @ x / (x @ x)`, where `x` sums to 0. Also returns that
    `y`, with `x` of length 1, and how far it is from solving its equation. `ones` is in the span,
    and `Y` is `(I - S) @ X`.
    """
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


def _rotate(X, HX):
    """The eigenvalues of `H` in the span of `X`, their vectors, and how far off those are."""
    values, turn = np.linalg.eigh(X.T @ HX)
    X = X @ turn
    return values, X, np.linalg.norm(HX @ turn - X * values, axis=0)


class _Products:
    """A matrix `S` to take steps with."""

    def __init__(self, S):
        self.S = S

    def times(self, X):
        return plus_times(self.S @ Matrix.from_dense(X)).new().to_dense()

    def recurrence(self, a, b):
        """A function that takes `before, X` to `X, (a * S + b * I) @ X - before`, often."""
        M = new_sparse(binary.times(a, self.S))
        M(binary.plus) << Vector.from_scalar(b, M.nrows, float).diag()

        def advance(before, X, steps):
            before, X = Matrix.from_dense(before), Matrix.from_dense(X)
            for _ in range(steps):
                before << unary.ainv(before)
                before(binary.plus) << plus_times(M @ X)  # faster than to make a new one
                before, X = X, before
            return before.to_dense(), X.to_dense()

        return advance


class _Solutions:
    """The `S` of `_by_solving`, to take steps with."""

    def __init__(self, H, zero, r):
        self.H = H
        self.zero = zero
        self.r = r

    def value(self, v):
        """The eigenvalue of `I - S` where the Laplacian has `v`."""
        return 2 - 2 * self.r / (v + self.H.shift)

    def times(self, X):
        Y = self.H.factors.solve(_without(X.copy(), self.zero))
        return 2 * self.r * _without(Y, self.zero) - X

    def recurrence(self, a, b):
        def advance(before, X, steps):
            for _ in range(steps):
                # One step can make a value that was missed grow by 1e12
                before, X = _capped(X, a * self.times(X) + b * X - before)
            return before, X

        return advance


class _Laplacian:
    """The matrix whose eigenvalues are looked for, and its factors."""

    def __init__(self, A, d, normalized):
        self.A = A
        self.d = d
        self.normalized = normalized

    @cached_property
    def _densest(self):
        """The most weight that any node has in edges to nodes whose degree is no lower.

        A hub has few of those. This is at most the greatest degree, and often far less.
        """
        rows, cols, weights = self.A.to_coo()
        keep = self.d[rows] <= self.d[cols]
        return np.bincount(rows[keep].astype(np.int64), weights[keep]).max()

    def greatest(self, t):
        """The most that `x @ D @ x` can be if `x @ (D - A) @ x < t`, for `x` of length 1.

        Or 1 for the normalized one. `_densest` counts each edge for an end `i`, and for the other
        `x[j]**2 <= (1 + c) * (x[i] - x[j])**2 + (1 + 1 / c) * x[i]**2`, for any `c > 0`.
        """
        if self.normalized:
            return 1
        dense = self._densest
        return min(dense + (t**0.5 + dense**0.5) ** 2, self.d.max())

    @cached_property
    def _in_a_sum(self):
        """The rounding in the longest sum, that over the edges of the largest hub.

        Equal terms are rounded the same way, so it grows with their number, not with its root. The
        most that was off in values known to 40 digits is twice this, for 30,000 edges.
        """
        most = self.A.reduce_rowwise("count").reduce("max").get(0)
        return np.finfo(float).eps + 3e-18 * most

    @property
    def rounding(self):
        """What may be left of an error of 0."""
        return 1e-14 + 4 * self._in_a_sum

    def check_size(self, value, *, dense=False):
        """Raise if rounding leaves less than about three digits of this eigenvalue.

        In a dense matrix, all of them get the rounding of the greatest, and more in a large one.
        """
        if dense:
            rounding = np.finfo(float).eps * max(len(self.d) / 500, 1) * self.diagonal.max()
        else:
            rounding = self._in_a_sum * self.greatest(max(value, 0))
        if value < 1000 * rounding:
            raise ValueError(
                "Some edges are so weak beside the others, or some paths so long, that rounding "
                "hides how the graph hangs together. Leave out the weakest edges, and take each "
                "connected component by itself"
            )

    def by_edges(self, X):
        """The eigenvalues in the span of `X`, and their vectors, to nearly all digits.

        `(D - A) @ x` is a sum of `A[i, j] * (x[i] - x[j])` over the edges. If `x` hardly changes
        along the heavy ones, so are these numbers small, and with them their rounding. That of
        `D @ x` is not. The roots of the eigenvalues are the singular values of a Cholesky factor.
        As they are closer together, small ones keep more digits.
        """
        rows, cols, weights = select.triu(self.A, 1).new().to_coo()
        X = X[:, ::-1]  # with the largest value first, `svd` loses fewer digits of the small ones
        Y = X / np.sqrt(self.d)[:, None] if self.normalized else X
        n, num = X.shape
        LY = np.zeros((n, num))
        step = _AT_ONCE // num + 1
        for start in range(0, len(rows), step):
            part = slice(start, start + step)
            ends = np.column_stack([rows[part], cols[part]])
            signs = np.tile([1.0, -1.0], len(ends))
            B = csr_array((signs, ends.ravel(), np.arange(0, ends.size + 1, 2)), (len(ends), n))
            LY += B.T @ (weights[part][:, None] * (B @ Y))
        try:
            R = np.linalg.cholesky(LY.T @ Y).T
        except np.linalg.LinAlgError:  # rounding hides the smallest
            return np.zeros(num), X
        _, roots, turn = np.linalg.svd(R)
        return roots[::-1] ** 2, X @ turn[::-1].T

    @cached_property
    def _scaled(self):
        n = self.A.nrows
        rows, cols, weights = self.A.to_coo()
        rows, cols = rows.astype(np.int32), cols.astype(np.int32)  # for SciPy
        if self.normalized:
            weights /= np.sqrt(self.d[rows] * self.d[cols])
        return csr_array((weights, (rows, cols)), (n, n))

    @cached_property
    def diagonal(self):
        """That of `D`, or of `I` for the normalized one."""
        return np.ones(len(self.d)) if self.normalized else self.d

    @cached_property
    def matrix(self):
        return (diags_array(self.diagonal) - self._scaled).tocsr()

    def takes_less(self, steps):
        """Whether to factorize takes less than so many products with `_PROBES` vectors."""
        n = len(self.d)
        call = 1e5  # in floating point operations, as all of this
        time = steps * (_PROBES * (2 * self.A.nvals + 10 * n) + call)
        return self.factors.take_less(time - 50 * call, solutions=50 * _PROBES)

    @cached_property
    def shift(self):
        """What to add to the diagonal, as the matrix has no inverse.

        On average a node has at most `_densest` in edges that are counted there, and each edge is
        in two degrees. So this is below `1e-12 * greatest`, which the greatest degree may not be.
        Without it the last pivot would be 0. With it, that is about 5 times what rounding makes
        of it, for 70,000 edges at a hub.
        """
        return 1e-12 * self.diagonal.mean()

    @cached_property
    def factors(self):
        return Factors(self._scaled, self.diagonal + self.shift)


class _GaveUp(Exception):
    """What to do where the search ends without an answer."""


class _Search:
    """What to do next for the smallest eigenvalues of `I - S`, and how many steps that took."""

    def __init__(self, n, max_iter, rng, other_way=None):
        self.n = n
        self.max_iter = max_iter
        self.rng = rng
        self.other_way = other_way  # a `_Laplacian` to factorize, if that takes less time
        self.steps = 0
        self.widest = min(_MOST_VECTORS, _MOST_NUMBERS // n, n // 3)
        self.looked_wide = False
        self._excess = inf
        self._past = False
        self._best = inf  # `excess` so far, and the rounds since then
        self._rounds = 0
        self.rounding = 0  # what the last steps may add to that of the matrix

    def random(self, num):
        return self.rng.standard_normal((self.n, min(num, self.n - 1)))

    def product(self, S, X):
        self.steps += 1
        return S.times(X)

    def look(self, S, X, values, errors, last, gap, excess, lowest, zero=None):
        """None if no eigenvalue below `values[last] - gap` was missed, or else a better `X`.

        `X` has the vectors for `values`, off by `errors`, and `excess` is how many times too much
        that is. `zero` has vectors to keep out of `X`. No eigenvalue but theirs is below `lowest`.
        """
        n = self.n
        error = np.sqrt(np.cumsum(errors**2))
        excess = max(excess, error[last] / (gap / 2))
        self._rounds += 1
        if excess < self._best / 2:
            self._best = excess
            self._rounds = 0
        elif self._rounds > 100:
            raise _GaveUp(
                "The error no longer gets smaller, maybe because of rounding, and more iterations "
                "do not help. Take a larger `tol`, or leave out the weakest edges"
            )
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
        Y = _without(self.random(_PROBES), found)
        Y = self._chebyshev(S, Y, top, degree, lowest, found)
        lengths = np.linalg.norm(Y, axis=0)
        if lengths.max() < _limit(n):
            return None
        X[:, -1] = Y[:, lengths.argmax()]  # mostly what was missed
        return X

    def _improve(self, S, X, values, last, gap, excess, lowest, zero):
        """Shrink all that is above the largest value, against the rest."""
        # Fewer vectors take less for a step, and more take fewer steps
        fewest = min(last + 1 + _EXTRA, len(values))
        nums = np.arange(fewest, len(values) + 1)
        num = nums[np.argmin([i / _growth(min(values[i - 1], 1.9), values[last]) for i in nums])]
        # With little gained, the last value may be there more often than `X` has room for. Then get
        # past it. Not twice in a row, as that does not tell it from others just above.
        self._past = excess > self._excess / 2 and not self._past
        self._excess = excess
        top = max(values[num - 1], values[last] + gap) if self._past else values[num - 1]
        top = min(top, 1.9)
        steps = _check_degree(self.n, top, lowest)
        if not self.looked_wide and num * steps > 50 * self.widest and not self._can_solve(inf):
            # Many small values may come before a gap, as with many groups of nodes that have few
            # edges between them. Some 50 steps with many vectors show how many.
            self.looked_wide = True
            X = np.hstack([X, self.random(max(self.widest - len(values), 0))])
            top = max(top, 0.05)
        else:
            self._check_time(steps, log(10 * excess) / _growth(top, values[last]))
            X = X[:, :num]
        degree = min(
            # As many as should do
            log(10 * excess) / _growth(top, values[last]),
            # More would leave too little of all but the smallest
            14 / _growth(top, values[0]),
            30 / _growth(top, lowest),
        )
        degree = min(ceil(degree), max(self.max_iter - self.steps, 0))
        X = self._chebyshev(S, X, top, degree, lowest, zero)
        self.rounding = 2e-16 * degree
        return X

    def _can_solve(self, steps):
        return self.other_way is not None and self.other_way.takes_less(steps)

    def _check_time(self, steps, now=0):
        """Give up if a check of so many steps, after some `now`, is too much."""
        too_many = self.steps + steps > self.max_iter
        # Where many values are nearly the same, `now` may be far more than it takes, and to solve
        # takes many solutions
        steps += min(now, steps)
        if too_many or (steps > _FEW and self._can_solve(steps)):
            raise _GaveUp(
                "Long paths, or many parts with few edges between them, bring the values near 0, "
                "and then it takes more: raise max_iter, or leave out the weakest edges and take "
                "each part by itself"
            )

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
    a, b = 4 / (2 - top), 2 * top / (2 - top)
    advance = S.recurrence(a, b)
    # Rounding brings `found` back, which grows faster than all else. Take it out in time. Between
    # two such times this is not quite the polynomial without `found`. That never made the check
    # weaker in 2,000 matrices made to defeat it, which is no proof.
    often = max(int(3 / _growth(top, lowest)), 1)
    before, X = X, (a * S.times(X) + b * X) / 2
    step = 1
    while True:
        if step % often == 0 or step >= degree:
            if found is not None:
                before, X = _without(before, found), _without(X, found)
            before, X = _capped(before, X)
        if step >= degree:
            return X
        steps = min(often - step % often, degree - step)
        before, X = advance(before, X, steps)
        step += steps


def _capped(before, X):
    """The same in proportion, but not too large for a float. It is enough to see that it grew."""
    size = np.abs(X).max()
    return (before * (1e50 / size), X * (1e50 / size)) if size > 1e50 else (before, X)


def _without(X, found):
    X -= found @ (found.T @ X)
    return X


def _orthonormal(X, found=None):
    """Columns of length 1, at right angles, with the span of `X` without `found`.

    By the products of the columns, as `np.linalg.qr` takes several times as long for many of them.
    """
    for _ in range(5):
        if found is not None:
            X = _without(X, found)
        X = X / np.linalg.norm(X, axis=0)
        sizes, turn = np.linalg.eigh(X.T @ X)
        X = X @ (turn / np.sqrt(np.maximum(sizes, 1e-15)))
        if sizes[0] > 0.1:  # Else the columns were nearly dependent, and rounding is too much
            break
    return X
