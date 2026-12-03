"""How a call whose integer sums could pass 2**63 ends, by the way it reaches this backend.

The kernels raise IntegerOverflowError, an OverflowError that is also a NotImplementedError.
Under `backend_priority` NetworkX takes it as a decline and answers itself, exactly, for a
NetworkX graph, and for this backend's graphs when `fallback_to_nx` is on. Called with
`backend="graphblas"`, NetworkX tries nothing else and raises its own NotImplementedError from
it. Called directly, the kernels raise it as it is.
"""

import re
from contextlib import contextmanager

import networkx as nx
import pytest

from graphblas_algorithms.algorithms.exceptions import IntegerOverflowError


@contextmanager
def declined(match=None):
    """The block calls with `backend="graphblas"`: NetworkX raises from this backend's error."""
    with pytest.raises(NotImplementedError) as info:
        yield
    assert type(info.value) is NotImplementedError
    assert isinstance(info.value.__cause__, IntegerOverflowError)
    if match is not None:
        assert re.search(match, str(info.value.__cause__))


@contextmanager
def graphblas_first(kind="algos", *, fallback_to_nx=False):
    """NetworkX tries this backend first in its `kind` priority list ("algos" or "generators").

    Only around the call under test: NetworkX's own algorithms call others, which would come here.
    """
    config = nx.config
    saved = list(getattr(config.backend_priority, kind)), config.fallback_to_nx
    setattr(config.backend_priority, kind, ["graphblas"])
    config.fallback_to_nx = fallback_to_nx
    try:
        yield
    finally:
        setattr(config.backend_priority, kind, saved[0])
        config.fallback_to_nx = saved[1]
