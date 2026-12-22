from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.shortest_paths._distance_batches import reverse
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import not_one_pair, should_run
from ..exception import (
    NetworkXError,
    NetworkXNoPath,
    NetworkXPointlessConcept,
    NetworkXUnbounded,
    NodeNotFound,
)
from . import weighted

__all__ = ["average_shortest_path_length", "has_path", "shortest_path"]


@should_run(not_one_pair)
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


def _not_one_pair(bound):
    if bound["method"] == "bellman-ford" and bound["weight"] is not None:
        return None  # NetworkX's Bellman-Ford does not stop when it reaches the target
    return not_one_pair(bound)


@should_run(_not_one_pair)
def shortest_path(G, source=None, target=None, weight=None, method="dijkstra"):
    if method not in ("dijkstra", "bellman-ford"):
        raise ValueError(f"method not supported: {method}")
    G = to_graph(G, weight=weight)
    if weight is not None:
        return _shortest_path_by_weight(G, source, target, weight, method == "dijkstra")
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


def _shortest_path_by_weight(G, source, target, weight, is_dijkstra):
    if source is None and target is None:
        if is_dijkstra:
            return weighted.all_pairs_dijkstra_path(G, weight=weight)
        return weighted.all_pairs_bellman_ford_path(G, weight)
    if source is not None and target is not None:
        if is_dijkstra:
            return weighted.bidirectional_dijkstra(G, source, target, weight)[1]
        return weighted.bellman_ford_path(G, source, target, weight)
    if is_dijkstra:
        paths_from = weighted.single_source_dijkstra_path
    else:
        paths_from = weighted.single_source_bellman_ford_path
    if target is None:
        return paths_from(G, source, weight=weight)
    paths = paths_from(reverse(G), target, weight=weight)
    return {node: path[::-1] for node, path in paths.items()}
