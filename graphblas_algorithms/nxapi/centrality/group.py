from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import few_given, should_run
from ..exception import NetworkXError, NodeNotFound

__all__ = [
    "group_closeness_centrality",
    "group_degree_centrality",
    "group_in_degree_centrality",
    "group_out_degree_centrality",
]


def group_closeness_centrality(G, S, weight=None):
    G = to_graph(G, weight=weight)
    # NetworkX's multi-source walk refuses these, in this order, before it starts.
    S = set(S)
    if not S:
        raise ValueError("sources must not be empty")
    for node in S:
        if node not in G._key_to_id:
            raise NodeNotFound(f"Node {node} not found in graph")
    try:
        return algorithms.group_closeness_centrality(G, S, weighted=weight is not None)
    except algorithms.exceptions.Unbounded as e:
        # What NetworkX's Dijkstra raises on a negative cycle.
        raise ValueError("Contradictory paths found:", "negative weights?") from e


@should_run(few_given("S"))
def group_degree_centrality(G, S):
    G = to_graph(G)
    _check_members(G, S)
    return algorithms.group_degree_centrality(G, S)


@should_run(few_given("S"))
@not_implemented_for("undirected")
def group_in_degree_centrality(G, S):
    G = to_directed_graph(G)
    _check_members(G, S)
    return algorithms.group_in_degree_centrality(G, S)


@should_run(few_given("S"))
@not_implemented_for("undirected")
def group_out_degree_centrality(G, S):
    G = to_directed_graph(G)
    _check_members(G, S)
    return algorithms.group_out_degree_centrality(G, S)


def _check_members(G, S):
    """Raise as NetworkX's `G.neighbors` does for the first member `G` does not have."""
    for node in S:
        if node not in G._key_to_id:
            kind = "digraph" if G.is_directed() else "graph"
            raise NetworkXError(f"The node {node} is not in the {kind}.")
