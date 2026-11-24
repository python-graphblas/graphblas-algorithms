from graphblas import io as gb_io

from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import check_nodelist
from ..exception import NetworkXError

__all__ = ["adjacency_matrix"]

# The formats `graphblas.io.to_scipy_sparse` builds directly. Any other goes through scipy's
# `asformat`, as in NetworkX, so the vocabulary and the error are NetworkX's.
_SCIPY_SPARSE_FORMATS = frozenset({"bsr", "coo", "csc", "csr", "dia", "dok", "lil"})


def adjacency_matrix(G, nodelist=None, dtype=None, weight="weight", *, format="csr"):
    G = to_graph(G, weight=weight, dtype=dtype)
    check_nodelist(G, nodelist)
    rv = linalg.adjacency_matrix(G, nodelist, dtype, is_weighted=weight is not None)
    if format in _SCIPY_SPARSE_FORMATS:
        return gb_io.to_scipy_sparse(rv, format=format)
    # Not `to_scipy_sparse`: it lowercases "CSR", which NetworkX refuses, and refuses None,
    # "array" and "dense", which NetworkX accepts.
    try:
        return gb_io.to_scipy_sparse(rv, format="coo").asformat(format)
    except ValueError as err:
        raise NetworkXError(f"Unknown sparse matrix format: {format}") from err
