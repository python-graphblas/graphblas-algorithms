from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.utils import not_implemented_for

from .exception import NetworkXError, NetworkXPointlessConcept, NodeNotFound

__all__ = ["lowest_common_ancestor"]


@not_implemented_for("undirected")
def lowest_common_ancestor(G, node1, node2, default=None):
    G = to_directed_graph(G)
    # NetworkX's checks, in its order. Ancestor sets are defined on a cycle too, but NetworkX
    # refuses one.
    if not algorithms.is_acyclic(G):
        raise NetworkXError("LCA only defined on directed acyclic graphs.")
    if len(G) == 0:
        raise NetworkXPointlessConcept("LCA meaningless on null graphs.")
    if missing := {node for node in (node1, node2) if node not in G}:
        raise NodeNotFound(f"Node(s) {missing} from pair {(node1, node2)} not in G.")
    return algorithms.lowest_common_ancestor(G, node1, node2, default=default)
