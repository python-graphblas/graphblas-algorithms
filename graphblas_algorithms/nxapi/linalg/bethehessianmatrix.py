from graphblas import io as gb_io

from graphblas_algorithms import linalg
from graphblas_algorithms.classes.graph import Graph, to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._cache import remembered
from .._utils import can_run, check_nodelist

__all__ = ["bethe_hessian_matrix"]


def _weights_converted(bound):
    """Decline a NetworkX graph with weights, which NetworkX's conversion would leave behind.

    NetworkX reads `weight` here without declaring it, so its conversion for this name carries
    no edge data. A backend graph is served: its values are read where they are `weight`'s,
    and otherwise every edge weighs 1, as NetworkX reads the graph.
    """
    G = bound["G"]
    if not isinstance(G, Graph) and remembered(G, ("edge attribute", "weight"), _has_weights):
        return (
            "NetworkX converts no edge data for bethe_hessian_matrix, which reads `weight`; "
            "a NetworkX graph with weights is left to the next backend or NetworkX"
        )
    return None


def _has_weights(G):
    return any("weight" in data for _u, _v, data in G.edges(data=True))


@can_run(_weights_converted)
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def bethe_hessian_matrix(G, r=None, nodelist=None):
    # NetworkX reads `weight` here without a parameter for it.
    G = to_undirected_graph(G, weight="weight")
    # No null-graph check: NetworkX divides by zero deriving `r` first, and so does the kernel.
    check_nodelist(G, nodelist, null_graph=False)
    return gb_io.to_scipy_sparse(linalg.bethe_hessian_matrix(G, r=r, nodelist=nodelist))
