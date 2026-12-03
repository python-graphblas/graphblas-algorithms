import functools

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._cache import _in_networkx_test_mode, remembered
from .._utils import should_run
from ..exception import NetworkXError, NetworkXPointlessConcept, NetworkXUnbounded, NodeNotFound

__all__ = ["average_shortest_path_length", "has_path"]


def has_path(G, source, target):
    G = to_graph(G)
    try:
        return algorithms.has_path(G, source, target)
    except KeyError as e:
        raise NodeNotFound(*e.args) from e


_METHODS = ("unweighted", "dijkstra", "bellman-ford", "floyd-warshall", "floyd-warshall-numpy")


@functools.cache
def _networkx_finds_negative_cycles(method):
    """Whether the installed NetworkX's Floyd-Warshall for `method` raises on a negative cycle.

    NetworkX 3.7's does, as this backend does; NetworkX 3.6's gives a number. The answer is kept
    for the process, so it comes from NetworkX's own code, called without dispatching it and
    without writing NetworkX's config, which other threads share. `floyd_warshall` raises only
    through `floyd_warshall_predecessor_and_distance`, whose own code calls nothing dispatched, so
    that is run for "floyd-warshall". `floyd_warshall_numpy`'s own code calls the dispatched
    `to_numpy_array`, which this backend does not implement; NetworkX's test mode hands that call
    to the backend under test anyway, where it raises pytest's xfail, so there the numpy method
    gets the other method's answer. Any other error counts as no, which leaves a graph with a
    negative weight to NetworkX.
    """
    import networkx as nx

    if method == "floyd-warshall-numpy" and _in_networkx_test_mode():
        return _networkx_finds_negative_cycles("floyd-warshall")
    try:
        # In the `try`: under a priority for `classes`, a backend may make this graph, as it likes.
        cycle = nx.DiGraph()
        cycle.add_edge(0, 1, weight=-2)
        cycle.add_edge(1, 0, weight=1)
        if method == "floyd-warshall":
            nx.floyd_warshall_predecessor_and_distance.orig_func(cycle)
        else:
            nx.floyd_warshall_numpy.orig_func(cycle)
    except nx.NetworkXUnbounded:
        return True
    except Exception:
        return False
    return False


def _has_negative_weight(G, weight):
    """Whether an edge of the NetworkX graph `G` has a `weight` below 0, read once a version."""

    def scan(G):
        try:
            return any(value < 0 for _u, _v, value in G.edges(data=weight, default=1))
        except TypeError:
            return True  # a value that does not compare with 0 may be anything

    return remembered(G, ("negative weight", weight), scan)


def _floyd_warshall_as_networkx(bound):
    # Without a negative weight there is no negative cycle, and every method gives one mean.
    method = bound.get("method")
    if (
        method in ("floyd-warshall", "floyd-warshall-numpy")
        and (weight := bound.get("weight")) is not None
        and not _networkx_finds_negative_cycles(method)
        and _has_negative_weight(bound["G"], weight)
    ):
        return (
            f"average_shortest_path_length with method={method!r} on a negative weight: this "
            "NetworkX's Floyd-Warshall gives a number for a negative cycle, where this backend "
            "raises NetworkXUnbounded; left to the next backend or NetworkX"
        )
    return None


@should_run(_floyd_warshall_as_networkx)
def average_shortest_path_length(G, weight=None, method=None):
    """The mean as NetworkX gives it, by any `method`.

    Every method gives one mean, and so does this backend, which finds its lengths alone. On a
    negative cycle it raises what NetworkX raises: `NetworkXUnbounded` for Bellman-Ford and,
    from NetworkX 3.7, Floyd-Warshall, and for Dijkstra a ValueError. NetworkX 3.6's
    Floyd-Warshall gives a number there; this backend raises for a backend graph and for
    `backend="graphblas"`, and where NetworkX would convert a graph with a negative weight for
    Floyd-Warshall, `should_run` leaves the call to it.
    """
    if method is None:
        method = "unweighted" if weight is None else "dijkstra"
    if method not in _METHODS:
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
        if method != "dijkstra":
            raise NetworkXUnbounded("Negative cycle detected.") from e
        # What NetworkX's Dijkstra raises on a negative cycle.
        raise ValueError("Contradictory paths found:", "negative weights?") from e
