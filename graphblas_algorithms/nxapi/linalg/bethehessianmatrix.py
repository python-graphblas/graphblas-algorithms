from graphblas import io as gb_io

from graphblas_algorithms import linalg
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, check_nodelist, undeclared_weight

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
    return gb_io.to_scipy_sparse(linalg.bethe_hessian_matrix(G, r=r, nodelist=nodelist))
