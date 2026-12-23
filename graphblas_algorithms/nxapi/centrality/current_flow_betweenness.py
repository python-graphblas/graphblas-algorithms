from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import Graph, to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, needs_positive_weights, should_run
from .betweenness import _edge_dict
from .current_flow_closeness import _by_strength

__all__ = ["current_flow_betweenness_centrality", "edge_current_flow_betweenness_centrality"]


def _self_loops(bound):
    G = bound["G"]
    if not isinstance(G, Graph) and any(node in others for node, others in G.adj.items()):
        return "NetworkX counts a current through each self-loop, which carries none"
    return None


@can_run(needs_positive_weights)
@should_run(_self_loops)
@not_implemented_for("directed")
def current_flow_betweenness_centrality(
    G, normalized=True, weight=None, dtype=float, solver="full"
):
    G = to_undirected_graph(G, weight=weight)
    result = _by_strength(
        algorithms.current_flow_betweenness_centrality, G, solver, weighted=weight is not None
    )
    n = len(G)
    return G.vector_to_nodemap(result * (1 / ((n - 1) * (n - 2) if normalized else 2)))


@can_run(needs_positive_weights)
@should_run(_self_loops)
@not_implemented_for("directed")
def edge_current_flow_betweenness_centrality(
    G, normalized=True, weight=None, dtype=float, solver="full"
):
    G = to_undirected_graph(G, weight=weight)
    result = _by_strength(
        algorithms.edge_current_flow_betweenness_centrality, G, solver, weighted=weight is not None
    )
    if (n := len(G)) > 1:
        result << result * (1 / (2 * ((n - 1) * (n - 2) if normalized else 2)))
    return _edge_dict(G, result)
