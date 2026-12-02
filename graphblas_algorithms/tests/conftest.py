"""Fixtures shared by this package's tests."""

from contextlib import contextmanager

import pytest


@contextmanager
def _first(kind):
    import networkx as nx

    config = nx.config.backend_priority
    before = list(getattr(config, kind)) if kind in config else None
    fallback = nx.config.fallback_to_nx
    setattr(config, kind, ["graphblas"])
    nx.config.fallback_to_nx = False
    try:
        yield
    finally:
        if before is None:
            delattr(config, kind)
        else:
            setattr(config, kind, before)
        nx.config.fallback_to_nx = fallback


@pytest.fixture
def backend_priority():
    """A context manager putting this backend first in one dispatch priority list.

    Its argument is "algos", "generators" or a dispatched name: NetworkX reads `generators`
    for a name whose result is a graph, and a name's own entry before either. NetworkX
    answers a call this backend declines when the inputs are NetworkX graphs; with
    `fallback_to_nx` off, one on this backend's graphs raises.
    """
    return _first


@pytest.fixture
def graphblas_generators(backend_priority):
    """`backend_priority("generators")` for the length of one test."""
    with backend_priority("generators"):
        yield
