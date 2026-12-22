from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import check_nodelist, to_scipy_sparse

__all__ = ["laplacian_matrix", "normalized_laplacian_matrix"]


def laplacian_matrix(G, nodelist=None, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.laplacian_matrix(G, nodelist)
    return to_scipy_sparse(rv)


def normalized_laplacian_matrix(G, nodelist=None, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.normalized_laplacian_matrix(G, nodelist)
    return to_scipy_sparse(rv)
