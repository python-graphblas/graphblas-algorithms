from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run
from ..exception import NetworkXError, NetworkXPointlessConcept, NetworkXUnbounded, NodeNotFound

__all__ = ["average_shortest_path_length", "has_path"]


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
