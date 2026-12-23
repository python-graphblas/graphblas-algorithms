from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.shortest_paths._distance_batches import reverse
from graphblas_algorithms.algorithms.shortest_paths.generic import paths_back
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import few_nodes, not_one_pair, should_run
from ..exception import (
    NetworkXError,
    NetworkXNoPath,
    NetworkXPointlessConcept,
    NetworkXUnbounded,
)
from . import unweighted, weighted

__all__ = [
    "all_pairs_all_shortest_paths",
    "all_shortest_paths",
    "average_shortest_path_length",
    "has_path",
    "shortest_path",
    "shortest_path_length",
    "single_source_all_shortest_paths",
]


@should_run(not_one_pair)
def has_path(G, source, target):
    G = to_graph(G)
    unweighted._check_ends(G, source, target)
    return algorithms.has_path(G, source, target)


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
        return algorithms.average_shortest_path_length(G, weighted=True)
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


def _by_hops(bound):
    """The `should_run` rule of what is one search if an end of the paths is given, else many."""
    if bound["weight"] is None and (bound["source"] is not None or bound.get("target") is not None):
        return few_nodes(bound)
    return None


def _not_one_path(bound):
    if bound["method"] == "bellman-ford" and bound["weight"] is not None:
        return None  # NetworkX's Bellman-Ford does not stop when it reaches the target
    return not_one_pair(bound) or _by_hops(bound)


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
    return unweighted.bidirectional_shortest_path(G, source, target)


def _not_one_unweighted_length(bound):
    # By weight NetworkX's search goes on until it takes the target up, half the graph on average
    return not_one_pair(bound) or _by_hops(bound) if bound["weight"] is None else None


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


def _predecessors(G, source, weight, method):
    if weight is None or method == "unweighted":
        return unweighted.predecessor(G, source)
    if method == "dijkstra":
        return weighted.dijkstra_predecessor_and_distance(G, source, weight=weight)[0]
    if method == "bellman-ford":
        return weighted.bellman_ford_predecessor_and_distance(G, source, weight=weight)[0]
    raise ValueError(f"method not supported: {method}")


@should_run(_by_hops)
def all_shortest_paths(G, source, target, weight=None, method="dijkstra"):
    G = to_graph(G, weight=weight)
    # Not a generator, so that these errors are raised at once, as in NetworkX
    return _to_target(_predecessors(G, source, weight, method), source, target)


def _to_target(preds, source, target):
    if target not in preds:
        raise NetworkXNoPath(f"Target {target} cannot be reached from given sources")
    yield from paths_back(preds, source, target)


@should_run(_by_hops)
def single_source_all_shortest_paths(G, source, weight=None, method="dijkstra"):
    G = to_graph(G, weight=weight)
    preds = _predecessors(G, source, weight, method)
    for node in preds:
        yield node, list(paths_back(preds, source, node))


def all_pairs_all_shortest_paths(G, weight=None, method="dijkstra"):
    G = to_graph(G, weight=weight)
    for source in G:
        yield source, dict(single_source_all_shortest_paths(G, source, weight, method))
