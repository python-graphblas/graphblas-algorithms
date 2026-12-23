from contextlib import contextmanager

from graphblas_algorithms.algorithms.exceptions import GraphBlasAlgorithmException

from .exception import NetworkXError


@contextmanager
def networkx_error():
    """Raise NetworkXError for whatever the library finds wrong; also as a decorator."""
    try:
        yield
    except GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e
