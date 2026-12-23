from graphblas_algorithms import linalg
from graphblas_algorithms.classes.graph import to_undirected_graph

from .._utils import can_run, check_nodelist, not_implemented_for, to_scipy, undeclared_weight

__all__ = ["bethe_hessian_matrix"]


@can_run(undeclared_weight)
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def bethe_hessian_matrix(G, r=None, nodelist=None):
    # NetworkX reads `weight` here without a parameter for it.
    G = to_undirected_graph(G, weight="weight")
    if r is None and G._A.nvals == 0:
        raise ZeroDivisionError("division by zero")  # as NetworkX derives `r`, before all else
    check_nodelist(G, nodelist)
    return to_scipy(linalg.bethe_hessian_matrix.unchecked(G, nodelist, weighted=True, r=r))
