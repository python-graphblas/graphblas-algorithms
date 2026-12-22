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
from . import unweighted, weighted

__all__ = ["average_shortest_path_length", "has_path", "shortest_path", "shortest_path_length"]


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


def _find(G, source, target, weight, method, suffix):
    """`shortest_path`, or with the suffix "_length" `shortest_path_length`, but not for a pair."""
    if weight is None:
        module, family, options = unweighted, "shortest_path", {}
    else:
        module, family = weighted, f"{method.replace('-', '_')}_path"
        options = {"weight": weight}
    if source is None and target is None:
        return getattr(module, f"all_pairs_{family}{suffix}")(G, **options)
    search = getattr(module, f"single_source_{family}{suffix}")
    if target is None:
        return search(G, source, **options)
    return search(reverse(G), target, **options)


def _check_method(method):
    if method not in ("dijkstra", "bellman-ford"):
        raise ValueError(f"method not supported: {method}")


def _not_one_path(bound):
    if bound["method"] == "bellman-ford" and bound["weight"] is not None:
        return None  # NetworkX's Bellman-Ford does not stop when it reaches the target
    return not_one_pair(bound)


@should_run(_not_one_path)
def shortest_path(G, source=None, target=None, weight=None, method="dijkstra"):
    _check_method(method)
    G = to_graph(G, weight=weight)
    if source is None or target is None:
        paths = _find(G, source, target, weight, method, "")
        if target is not None:
            paths = {node: path[::-1] for node, path in paths.items()}
        return paths
    if weight is not None:
        if method == "dijkstra":
            return weighted.bidirectional_dijkstra(G, source, target, weight)[1]
        return weighted.bellman_ford_path(G, source, target, weight)
    for kind, node in (("Source", source), ("Target", target)):
        if node not in G:
            raise NodeNotFound(f"{kind} {node} is not in G")
    try:
        return algorithms.bidirectional_shortest_path(G, source, target)
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(*e.args) from e


def _not_one_unweighted_length(bound):
    # By weight NetworkX's search goes on until it takes the target up, half the graph on average
    return not_one_pair(bound) if bound["weight"] is None else None


@should_run(_not_one_unweighted_length)
def shortest_path_length(G, source=None, target=None, weight=None, method="dijkstra"):
    _check_method(method)
    G = to_graph(G, weight=weight)
    if source is None or target is None:
        return _find(G, source, target, weight, method, "_length")
    if weight is None:
        return len(shortest_path(G, source, target)) - 1
    if method == "dijkstra":
        return weighted.dijkstra_path_length(G, source, target, weight)
    return weighted.bellman_ford_path_length(G, source, target, weight)
