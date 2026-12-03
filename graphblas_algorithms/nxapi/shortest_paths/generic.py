from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run
from ..exception import (
    NetworkXError,
    NetworkXNoPath,
    NetworkXPointlessConcept,
    NetworkXUnbounded,
    NodeNotFound,
)

__all__ = ["average_shortest_path_length", "has_path", "shortest_path"]


def has_path(G, source, target):
    G = to_graph(G)
    try:
        return algorithms.has_path(G, source, target)
    except KeyError as e:
        raise NodeNotFound(*e.args) from e


def _single_source(bound):
    # Floyd-Warshall answers a negative cycle with a number, where the walk here raises.
    if (method := bound.get("method")) not in (None, "unweighted", "dijkstra", "bellman-ford"):
        return (
            "average_shortest_path_length answers the single-source methods; networkx serves "
            f"method={method!r}"
        )
    return None


@can_run(_single_source)
def average_shortest_path_length(G, weight=None, method=None):
    if (reason := _single_source({"method": method})) is not None:
        raise NotImplementedError(reason)
    if method is None:
        method = "unweighted" if weight is None else "dijkstra"
    G = to_graph(G, weight=None if method == "unweighted" else weight)
    try:
        return algorithms.average_shortest_path_length(G)
    except algorithms.exceptions.PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e
    except algorithms.exceptions.NoPath as e:
        strongly = "strongly " if G.is_directed() else ""
        raise NetworkXError(f"Graph is not {strongly}connected.") from e
    except algorithms.exceptions.Unbounded as e:
        if method == "bellman-ford":
            raise NetworkXUnbounded("Negative cycle detected.") from e
        # What NetworkX's Dijkstra raises on a negative cycle.
        raise ValueError("Contradictory paths found:", "negative weights?") from e


def _served_form(bound):
    # A walk by levels; NetworkX's Dijkstra and Bellman-Ford serve the weighted forms.
    if bound.get("weight") is not None:
        return "shortest_path is served without `weight`; networkx serves the weighted forms"
    # NetworkX's search out of both ends of a pair reaches a few nodes, where a conversion costs
    # every edge; on a cached conversion the walks here took longer too. A graph of this
    # backend's own is served, having nothing to fall back on.
    if (
        bound.get("source") is not None
        and bound.get("target") is not None
        and hasattr(bound.get("G"), "_adj")
    ):
        return (
            "networkx serves a path between two nodes of its own graph, as its search from "
            "both ends costs less than a conversion"
        )
    return None


@can_run(_served_form)
def shortest_path(G, source=None, target=None, weight=None, method="dijkstra"):
    """The unweighted forms: paths that may differ from NetworkX's (see the notes)."""
    if method not in ("dijkstra", "bellman-ford"):
        raise ValueError(f"method not supported: {method}")
    bound = {"G": G, "source": source, "target": target, "weight": weight}
    if (reason := _served_form(bound)) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    if source is None:
        if target is None:
            return algorithms.all_pairs_shortest_path(G)
        # NetworkX walks out of the target on the reversed graph, so its message says "Source".
        if target not in G:
            raise NodeNotFound(f"Source {target} not in G")
        return algorithms.single_target_shortest_path(G, target)
    if target is None:
        if source not in G:
            raise NodeNotFound(f"Source {source} not in G")
        return algorithms.single_source_shortest_path(G, source)
    if source not in G:
        raise NodeNotFound(f"Source {source} is not in G")
    if target not in G:
        raise NodeNotFound(f"Target {target} is not in G")
    try:
        return algorithms.bidirectional_shortest_path(G, source, target)
    except algorithms.exceptions.NoPath as e:
        raise NetworkXNoPath(*e.args) from e
