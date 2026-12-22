from graphblas import io as gb_io

from graphblas_algorithms import linalg
from graphblas_algorithms.classes.graph import Graph, to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, check_nodelist

__all__ = ["bethe_hessian_matrix"]


def _unweighted_only(bound):
    """Decline a weighted graph.

    NetworkX reads `weight` here without declaring it, so a NetworkX graph's weights never
    reach this backend; a backend graph's values may be another attribute's, so it is
    declined whenever it has any.
    """
    G = bound["G"]
    if isinstance(G, Graph):
        weighted = G._weight is not None
    else:
        weighted = any("weight" in data for _u, _v, data in G.edges(data=True))
    if weighted:
        return "bethe_hessian_matrix is unweighted here; networkx serves a weighted graph"
    return None


@can_run(_unweighted_only)
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def bethe_hessian_matrix(G, r=None, nodelist=None):
    # NetworkX reads `weight` here without a parameter for it.
    G = to_undirected_graph(G, weight="weight")
    # No null-graph check: NetworkX divides by zero deriving `r` first, and so does the kernel.
    check_nodelist(G, nodelist, null_graph=False)
    return gb_io.to_scipy_sparse(linalg.bethe_hessian_matrix(G, r=r, nodelist=nodelist))
