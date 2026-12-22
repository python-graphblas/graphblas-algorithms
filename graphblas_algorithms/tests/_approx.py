import pytest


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


def outcome(func, *args, **kwargs):
    """What `func` returns, a mapping as a plain dict, or the type and message of its exception."""
    try:
        rv = func(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)
    return dict(rv) if hasattr(rv, "keys") else rv
