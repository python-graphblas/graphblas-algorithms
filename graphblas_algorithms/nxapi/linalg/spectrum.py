from networkx.utils import not_implemented_for

from graphblas_algorithms import linalg
from graphblas_algorithms.classes.digraph import (
    to_directed_graph,
    to_graph,
    to_undirected_graph,
)

from .._utils import can_run, check_nodelist, undeclared_weight

__all__ = [
    "adjacency_spectrum",
    "bethe_hessian_spectrum",
    "laplacian_spectrum",
    "magnetic_spectrum",
    "modularity_spectrum",
    "normalized_laplacian_spectrum",
]


def adjacency_spectrum(G, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, None)
    return linalg.adjacency_spectrum(G, weighted=True)


def laplacian_spectrum(G, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, None)
    return linalg.laplacian_spectrum(G, weighted=True)


# NetworkX refuses in `magnetic_laplacian_matrix`, which its function calls
@not_implemented_for("undirected")
def magnetic_spectrum(G, *, q=0.25, weight="weight", normalized=False):
    G = to_directed_graph(G, weight=weight)
    # No `check_nodelist`: NetworkX has an empty answer for no nodes
    return linalg.magnetic_spectrum(G, q=q, normalized=normalized, weighted=True)


def normalized_laplacian_spectrum(G, weight="weight"):
    G = to_graph(G, weight=weight)
    check_nodelist(G, None)
    return linalg.normalized_laplacian_spectrum.unchecked(G, weighted=True)


def modularity_spectrum(G):
    G = to_graph(G)
    check_nodelist(G, None)
    if G._A.nvals == 0:  # NetworkX's matrix is all NaN, and SciPy refuses it
        raise ValueError("array must not contain infs or NaNs")
    return linalg.modularity_spectrum(G, weighted=False)


@can_run(undeclared_weight)
@not_implemented_for("directed")
def bethe_hessian_spectrum(G, r=None):
    # As `bethe_hessian_matrix`, which NetworkX calls here
    G = to_undirected_graph(G, weight="weight")
    if r is None and G._A.nvals == 0:
        raise ZeroDivisionError("division by zero")
    check_nodelist(G, None)
    return linalg.bethe_hessian_spectrum.unchecked(G, weighted=True, r=r)
