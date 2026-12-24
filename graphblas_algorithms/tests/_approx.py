import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment


def approx(value, rel=1e-12):
    """`value` with the floats inside its dicts, lists and tuples compared within a tolerance.

    `pytest.approx` takes a flat dict or list of numbers only.
    """
    if isinstance(value, float):
        return pytest.approx(value, rel=rel)
    if isinstance(value, dict):
        return {k: approx(v, rel) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(approx(v, rel) for v in value)
    return value


def matched(got, expected):
    """The values of `got` in the order of `expected`, each beside the one that it is nearest to.

    For eigenvalues, which LAPACK gives in no set order, and not always in the same one twice for
    the same matrix. Sorting them would part those that differ only in their last digits.
    """
    got, expected = np.asarray(got), np.asarray(expected)
    assert got.shape == expected.shape
    return got[linear_sum_assignment(np.abs(expected[:, None] - got[None, :]))[1]]


class Unordered:
    """Numbers that are equal to others like them in any order."""

    __hash__ = None  # equal ones differ in their last digits

    def __init__(self, values):
        self.values = np.asarray(values)

    def __eq__(self, other):
        if not isinstance(other, Unordered):
            return NotImplemented
        if self.values.shape != other.values.shape:
            return False
        atol = 1e-6 * max(1, np.abs(other.values).max(initial=0))
        return np.allclose(matched(self.values, other.values), other.values, rtol=0, atol=atol)

    def __repr__(self):
        return f"Unordered({self.values.tolist()})"


def outcome(func, *args, **kwargs):
    """What `func` returns, or the type and message of its exception."""
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)
