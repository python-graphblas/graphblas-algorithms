from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run
from ..exception import NetworkXError, NodeNotFound

__all__ = [
    "group_closeness_centrality",
    "group_degree_centrality",
    "group_in_degree_centrality",
    "group_out_degree_centrality",
]


def _unweighted(bound):
    # The walk counts steps and never reads an edge's value.
    if bound.get("weight") is not None:
        return "group_closeness_centrality is unweighted here; networkx serves weights"
    return None


@can_run(_unweighted)
def group_closeness_centrality(G, S, weight=None):
    # Every argument, as `can_run` binds them, so the rule sees here what it sees there.
    if (reason := _unweighted({"G": G, "S": S, "weight": weight})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    # NetworkX's multi-source walk refuses these, in this order, before it starts.
    S = set(S)
    if not S:
        raise ValueError("sources must not be empty")
    for node in S:
        if node not in G._key_to_id:
            raise NodeNotFound(f"Node {node} not found in graph")
    return algorithms.group_closeness_centrality(G, S)


def group_degree_centrality(G, S):
    G = to_graph(G)
    _check_members(G, S)
    return algorithms.group_degree_centrality(G, S)


@not_implemented_for("undirected")
def group_in_degree_centrality(G, S):
    G = to_directed_graph(G)
    _check_members(G, S)
    return algorithms.group_in_degree_centrality(G, S)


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
