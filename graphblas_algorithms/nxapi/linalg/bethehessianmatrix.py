from graphblas_algorithms import linalg
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run

__all__ = ["bethe_hessian_matrix"]


def _unweighted_only(bound):
    """Decline a graph whose edges carry `weight`.

    NetworkX builds this matrix from `weight` but has no parameter naming it, so it asks the
    conversion for no edge data and the weights never reach this backend.
    """
    edges = getattr(bound["G"], "edges", None)  # a backend graph has no edge dicts to read
    if edges is not None and any("weight" in data for _u, _v, data in edges(data=True)):
        return "bethe_hessian_matrix is unweighted here; networkx serves a weighted graph"
    return None


@can_run(_unweighted_only)
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def bethe_hessian_matrix(G, r=None, nodelist=None):
    G = to_undirected_graph(G)
    return linalg.bethe_hessian_matrix(G, r=r, nodelist=nodelist)
