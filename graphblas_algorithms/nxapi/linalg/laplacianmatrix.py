from graphblas import io as gb_io

from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import check_nodelist

__all__ = ["laplacian_matrix", "normalized_laplacian_matrix"]


def laplacian_matrix(G, nodelist=None, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.laplacian_matrix(G, nodelist, is_weighted=weight is not None)
    return gb_io.to_scipy_sparse(rv)


def normalized_laplacian_matrix(G, nodelist=None, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.normalized_laplacian_matrix(G, nodelist, is_weighted=weight is not None)
    return gb_io.to_scipy_sparse(rv)
