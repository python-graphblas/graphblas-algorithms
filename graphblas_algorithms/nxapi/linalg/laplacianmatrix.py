from graphblas import io as gb_io

from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import _read_apart, _signs, check_nodelist

__all__ = ["laplacian_matrix", "normalized_laplacian_matrix"]


def laplacian_matrix(G, nodelist=None, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.laplacian_matrix(G, nodelist, is_weighted=weight is not None)
    return gb_io.to_scipy_sparse(rv)


def normalized_laplacian_matrix(G, nodelist=None, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    if weight is not None and (_read_apart(G)[0] or _signs(G)[1]):
        return _normalized_laplacian_as_networkx(G, nodelist)
    rv = linalg.normalized_laplacian_matrix(G, nodelist, is_weighted=weight is not None)
    return gb_io.to_scipy_sparse(rv)


def _normalized_laplacian_as_networkx(G, nodelist):
    """NetworkX's own arithmetic on the same SciPy array, for a NaN or a negative weight.

    Such a weight can make a node's weight sum NaN or negative, so that 1 / sqrt(sum) is NaN,
    and NetworkX's sparse products then put NaN only where `L = D - A` has an entry: SciPy
    drops a zero there, as at an edge of weight 0, or at a node whose other weights sum to 0.
    The sign of a sum that cancels follows the order of addition, which is SciPy's here too.
    """
    import numpy as np
    import scipy as sp

    if nodelist is None:
        A = G._A
    else:
        ids = G.list_to_ids(nodelist)
        A = G._A[ids, ids].new()
    A = sp.sparse.csr_array(gb_io.to_scipy_sparse(A, format="csr"))
    n, _ = A.shape
    diags = A.sum(axis=1)
    D = sp.sparse.dia_array((diags, 0), shape=(n, n)).tocsr()
    L = D - A
    with np.errstate(divide="ignore"):
        diags_sqrt = 1.0 / np.sqrt(diags)
    diags_sqrt[np.isinf(diags_sqrt)] = 0
    DH = sp.sparse.dia_array((diags_sqrt, 0), shape=(n, n)).tocsr()
    return DH @ (L @ DH)
