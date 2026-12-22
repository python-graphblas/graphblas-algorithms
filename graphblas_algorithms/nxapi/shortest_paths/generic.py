from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, should_run
from ..exception import (
    NetworkXError,
    NetworkXNoPath,
    NetworkXPointlessConcept,
    NetworkXUnbounded,
    NodeNotFound,
)

__all__ = ["average_shortest_path_length", "has_path", "shortest_path"]


def _not_one_pair(bound):
    if bound.get("source") is not None and bound.get("target") is not None:
        return "NetworkX finds one path faster than the graph is converted"
    return None


@should_run(_not_one_pair)
def has_path(G, source, target):
    G = to_graph(G)
    try:
        return algorithms.has_path(G, source, target)
    except KeyError as e:
        raise NodeNotFound(*e.args) from e


_METHODS = {"unweighted", "dijkstra", "bellman-ford", "floyd-warshall", "floyd-warshall-numpy"}


def average_shortest_path_length(G, weight=None, method=None):
    # `method` decides whether weights are read and which error a negative cycle raises. The
    # lengths themselves are found one way.
    if method is None:
        method = "unweighted" if weight is None else "dijkstra"
    elif method not in _METHODS:
        raise ValueError(f"method not supported: {method}")
    G = to_graph(G, weight=None if method == "unweighted" else weight)
    try:
        return algorithms.average_shortest_path_length(G)
    except algorithms.exceptions.PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e
    except algorithms.exceptions.NoPath as e:
        strongly = "strongly " if G.is_directed() else ""
        raise NetworkXError(f"Graph is not {strongly}connected.") from e
    except algorithms.exceptions.Unbounded as e:
        if method == "dijkstra":
            raise ValueError("Contradictory paths found:", "negative weights?") from e
        raise NetworkXUnbounded("Negative cycle detected.") from e


def _unweighted(bound):
    if bound.get("weight") is not None:
        return "`weight` is not supported"
    return None


@can_run(_unweighted)
@should_run(_not_one_pair)
def shortest_path(G, source=None, target=None, weight=None, method="dijkstra"):
    if method not in ("dijkstra", "bellman-ford"):
        raise ValueError(f"method not supported: {method}")
    if (reason := _unweighted({"weight": weight})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    if source is None and target is None:
        return algorithms.all_pairs_shortest_path(G)
    if source is None or target is None:
        # NetworkX calls either one the source here
        if (node := target if source is None else source) not in G:
            raise NodeNotFound(f"Source {node} not in G")
        if source is None:
            return algorithms.single_target_shortest_path(G, target)
        return algorithms.single_source_shortest_path(G, source)
    for kind, node in (("Source", source), ("Target", target)):
        if node not in G:
            raise NodeNotFound(f"{kind} {node} is not in G")
    try:
        return algorithms.bidirectional_shortest_path(G, source, target)
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(*e.args) from e
