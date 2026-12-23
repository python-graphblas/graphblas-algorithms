from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import node_sets, weak_component_labels
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run

__all__ = ["bridge_components", "k_edge_components", "k_edge_subgraphs"]


@not_implemented_for("directed")
def bridge_components(G):
    G = to_undirected_graph(G)
    bridges = algorithms.bridges(G)
    yield from node_sets(G, weak_component_labels(G._A.dup(mask=~bridges.S)))


def _small_k(bound):
    """Above that, NetworkX computes a maximum flow for each node, which is not done here."""
    if bound["k"] > (1 if bound["G"].is_directed() else 2):
        return "`k` can be at most 2, or 1 in a directed graph"
    return None


@can_run(_small_k)
def k_edge_components(G, k):
    if k < 1:
        raise ValueError("k cannot be less than 1")
    if (reason := _small_k({"G": G, "k": k})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    if G.is_directed():
        return algorithms.strongly_connected_components(G)
    return algorithms.connected_components(G) if k == 1 else bridge_components(G)


@can_run(_small_k)
def k_edge_subgraphs(G, k):
    return k_edge_components(to_graph(G), k)  # the same for such a `k`
