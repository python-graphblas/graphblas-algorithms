from graphblas import io as gb_io

from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import check_nodelist
from ..exception import NetworkXError

__all__ = ["adjacency_matrix"]


def adjacency_matrix(G, nodelist=None, dtype=None, weight="weight", *, format="csr"):
    G = to_graph(G, weight=weight, dtype=dtype)
    check_nodelist(G, nodelist)
    rv = linalg.adjacency_matrix(G, nodelist, weighted=weight is not None, dtype=dtype)
    try:
        return gb_io.to_scipy_sparse(rv).asformat(format)
    except ValueError as err:
        raise NetworkXError(f"Unknown sparse matrix format: {format}") from err
