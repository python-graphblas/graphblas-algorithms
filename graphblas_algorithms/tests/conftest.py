"""Fixtures shared by this package's tests."""

from contextlib import contextmanager

import pytest


@contextmanager
def _first(kind):
    import networkx as nx

    config = nx.config.backend_priority
    before, fallback = list(getattr(config, kind)), nx.config.fallback_to_nx
    setattr(config, kind, ["graphblas"])
    nx.config.fallback_to_nx = False
    try:
        yield
    finally:
        setattr(config, kind, before)
        nx.config.fallback_to_nx = fallback


@pytest.fixture
def backend_priority():
    """A context manager putting this backend first in one dispatch priority list.

    Its argument is "algos" or "generators", the list NetworkX reads for a name whose result
    is a graph. NetworkX answers a call this backend declines when the inputs are NetworkX
    graphs; with `fallback_to_nx` off, one on this backend's graphs raises.
    """
    return _first


@pytest.fixture
def graphblas_generators(backend_priority):
    """`backend_priority("generators")` for the length of one test."""
    with backend_priority("generators"):
        yield
