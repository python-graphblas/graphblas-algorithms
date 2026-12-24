from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph

from .._utils import check_dense_nodelist, check_nodelist, to_scipy

__all__ = ["laplacian_matrix", "magnetic_laplacian_matrix", "normalized_laplacian_matrix"]


def laplacian_matrix(G, nodelist=None, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.laplacian_matrix(G, nodelist, weighted=True)
    return to_scipy(rv)


def magnetic_laplacian_matrix(G, *, nodelist=None, normalized=False, q=0.25, weight="weight"):
    G = to_directed_graph(G, weight=weight)
    # Not `check_nodelist`: NetworkX has a 0 by 0 answer for no nodes
    check_dense_nodelist(G, nodelist)
    rv = linalg.magnetic_laplacian_matrix(G, nodelist, q=q, normalized=normalized, weighted=True)
    return to_scipy(rv)


def normalized_laplacian_matrix(G, nodelist=None, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, nodelist)
    rv = linalg.normalized_laplacian_matrix.unchecked(G, nodelist, weighted=True)
    return to_scipy(rv)
