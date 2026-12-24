import math

import networkx as nx
import numpy as np
import pytest

from graphblas_algorithms.interface import Dispatcher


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
    """What `func` returns, or the type and message of its exception."""
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)


def comparable(value, depth=0):
    """`value` reduced to something two answers can be compared by, each scalar's type kept.

    An integer hop count and a float distance compare equal in Python.
    """
    if depth > 4:
        return repr(value)
    value = Dispatcher.convert_to_nx(value)
    if isinstance(value, nx.Graph):
        return (
            sorted(value.nodes(data=True), key=repr),
            sorted(value.edges(data=True), key=repr),
            dict(value.graph),
        )
    if isinstance(value, np.ndarray):
        return str(value.dtype), value.tolist()
    if type(value).__module__.startswith("scipy.sparse"):
        return str(value.dtype), value.toarray().tolist()
    if hasattr(value, "items") and not isinstance(value, str):
        return {key: comparable(val, depth + 1) for key, val in value.items()}
    if isinstance(value, float) and math.isnan(value):
        return "float", "nan"  # nan is not equal to itself, so compare it by name
    if isinstance(value, str | bytes) or not hasattr(value, "__iter__"):
        return type(value).__name__, value
    return [comparable(item, depth + 1) for item in value]
