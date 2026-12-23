"""Iterations that repeat a step until its result no longer changes."""

import numpy as np
from graphblas import Vector, binary, monoid, unary
from graphblas.core.utils import output_type

from .exceptions import ConvergenceFailure


def normalize(x, how):
    how = how.lower()
    if how == "l1":
        denom = x.reduce().get(0)
    elif how == "l2":
        denom = (x @ x).get(0) ** 0.5
        # The squares may be out of range, or so small that they lose digits, and the values not
        if not 1e-140 < denom < np.inf:
            x *= 1.0 / (unary.abs(x).new().reduce(monoid.max).get(0) or 1.0)
            denom = (x @ x).get(0) ** 0.5
    elif how == "linf":
        denom = x.reduce(monoid.max).get(0)
    else:
        raise ValueError(f"Unknown normalization method: {how}")
    try:
        x *= 1.0 / denom
    except ZeroDivisionError:  # pragma: no cover
        pass
    return x


def length(x):
    """The L2 norm of `x`, also where the squares are out of a float's range."""
    return (x @ normalize(x.dup(), "L2")).get(0)


def is_zero(x):
    """Whether `x` has no value but 0."""
    return (x @ x).get(0) == 0


class TotalChange(float):
    """A `tol` to compare the change itself with, as NetworkX does, and not its share of the sum."""


def step_change(xprev, x, tol):
    """The sum of `abs(xprev - x)`, over that of `abs(x)` unless `tol` is a TotalChange.

    The share means the same for a graph of any size, however the values are scaled. It is NaN once
    the values are too large to add up. This modifies `xprev`.
    """
    xprev << binary.minus(xprev | x)
    xprev << unary.abs(xprev)
    change = xprev.reduce().get(0)
    if change == 0 or isinstance(tol, TotalChange):
        return change
    xprev << unary.abs(x)
    total = xprev.reduce().get(0)
    if total == np.inf:
        return np.nan
    return change / total if total else np.inf


def is_answer(x, change, tol):
    """Whether an iteration may return `x`: the last `change` is below `tol`, and it is finite."""
    if tol is not None and (change is None or not change < tol):
        return False
    total = x.reduce() if output_type(x) is Vector else x.reduce_scalar()
    return bool(np.isfinite(total.new().get(0)))


def failure(G, max_iter, change=None, result=None, hint=None, *, needs_positive=False):
    """The ConvergenceFailure to raise, which says so if the edge weights can be the reason."""
    if not np.isfinite(G._A.to_coo(rows=False, columns=False)[2]).all():
        hint = "The edge weights must not be NaN or infinite"
    elif needs_positive and G.get_property("has_negative_edges+"):
        hint = "The edge weights must not be negative"
    return ConvergenceFailure(max_iter, change, result, hint)
