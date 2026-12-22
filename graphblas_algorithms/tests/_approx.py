import pytest


def approx(value):
    """`value` with the floats inside its dicts, lists and tuples compared within a tolerance.

    `pytest.approx` takes a flat dict or list of numbers only.
    """
    if isinstance(value, float):
        return pytest.approx(value, rel=1e-12)
    if isinstance(value, dict):
        return {k: approx(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(map(approx, value))
    return value
