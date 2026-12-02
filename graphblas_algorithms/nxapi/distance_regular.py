from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.distance_regular import NotDistanceRegular
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run
from .distance_measures import diameter  # noqa: F401 (where NetworkX's module has it)
from .exception import NetworkXError, NetworkXPointlessConcept

__all__ = ["intersection_array", "is_distance_regular", "is_strongly_regular"]


def _intersection_array(G):
    try:
        return algorithms.intersection_array(G)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e
    except NotDistanceRegular as e:
        raise NetworkXError(*e.args) from e


def _regular_graphs_only(name):
    def hook(bound):
        G = bound["G"]
        # A backend graph is already converted; a directed one raises in either place.
        if not hasattr(G, "_adj") or G.is_directed():
            return None
        degrees = iter(G.degree)
        first = next(degrees, None)
        if first is None:
            return None
        # NetworkX reads the degrees first and answers a graph that is not regular at once;
        # stop at the first one that differs.
        for _, degree in degrees:
            if degree != first[1]:
                return f"{name} of a graph that is not regular is quick in networkx; it serves it"
        return None

    return hook


# NetworkX's `is_distance_regular` has no decorator of its own; the `intersection_array` it
# calls raises NetworkXNotImplemented for a directed graph, which it does not catch.
@can_run(_regular_graphs_only("is_distance_regular"))
@not_implemented_for("directed")
def is_distance_regular(G):
    G = to_undirected_graph(G)
    try:
        _intersection_array(G)
    except NetworkXError:
        return False
    return True


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def intersection_array(G):
    G = to_undirected_graph(G)
    return _intersection_array(G)


@can_run(_regular_graphs_only("is_strongly_regular"))
@not_implemented_for("directed")
@not_implemented_for("multigraph")
def is_strongly_regular(G):
    G = to_undirected_graph(G)
    try:
        b, _ = _intersection_array(G)
    except NetworkXError:
        return False
    # NetworkX asks `diameter(G) == 2`; a distance-regular graph's diameter is the length of `b`.
    return len(b) == 2
