from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import check_nodelist

__all__ = [
    "adjacency_spectrum",
    "laplacian_spectrum",
    "modularity_spectrum",
    "normalized_laplacian_spectrum",
]


def adjacency_spectrum(G, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, None)
    return linalg.adjacency_spectrum(G, is_weighted=weight is not None)


def laplacian_spectrum(G, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, None)
    return linalg.laplacian_spectrum(G, is_weighted=weight is not None)


def normalized_laplacian_spectrum(G, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, None)
    return linalg.normalized_laplacian_spectrum(G, is_weighted=weight is not None)


def modularity_spectrum(G):
    G = to_graph(G)
    check_nodelist(G, None)
    return linalg.modularity_spectrum(G)
