from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .exception import NetworkXNotImplemented

__all__ = ["k_truss"]


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def k_truss(G, k):
    G = to_undirected_graph(G, dtype=bool)
    if G.get_property("has_self_edges"):
        # A k-truss is defined on simple graphs; the message is NetworkX's.
        raise NetworkXNotImplemented(
            "Input graph has self loops which is not permitted; "
            "Consider using G.remove_edges_from(nx.selfloop_edges(G))."
        )
    return algorithms.k_truss(G, k)
