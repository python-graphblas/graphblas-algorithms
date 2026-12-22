from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, check_nodelist, undeclared_weight

__all__ = [
    "adjacency_spectrum",
    "bethe_hessian_spectrum",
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


@can_run(undeclared_weight)
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def bethe_hessian_spectrum(G, r=None):
    # As `bethe_hessian_matrix`, which NetworkX calls here
    G = to_undirected_graph(G, weight="weight")
    if r is None and G._A.nvals == 0:
        raise ZeroDivisionError("division by zero")
    check_nodelist(G, None)
    return linalg.bethe_hessian_spectrum(G, r=r)
