from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import (
    can_run,
    check_dijkstra_weights,
    check_finite_weights,
    check_float_sums,
)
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
    if method == "dijkstra":
        check_dijkstra_weights(G, "average_shortest_path_length")
    elif method == "bellman-ford":
        # NetworkX's Bellman-Ford drops an edge of NaN or +inf weight (`bellman_ford_graph`),
        # but its test for a graph in pieces counts it, and its sum skips the pairs it leaves.
        check_finite_weights(G, "average_shortest_path_length")
        check_float_sums(G, "average_shortest_path_length")
    try:
        return algorithms.average_shortest_path_length(G)
    except algorithms.exceptions.PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e
    except algorithms.exceptions.NoPath as e:
        strongly = "strongly " if G.is_directed() else ""
        raise NetworkXError(f"Graph is not {strongly}connected.") from e
    except algorithms.exceptions.Unbounded as e:
        # Only Bellman-Ford serves negative weights.
        raise NetworkXUnbounded("Negative cycle detected.") from e
