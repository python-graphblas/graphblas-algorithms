from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.distance_regular import NotDistanceRegular
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .distance_measures import diameter  # noqa: F401 (NetworkX's module has it too)
from .exception import NetworkXError, NetworkXPointlessConcept

__all__ = ["intersection_array", "is_distance_regular", "is_strongly_regular"]


@not_implemented_for("directed")
def is_distance_regular(G):
    G = to_undirected_graph(G)
    try:
        return algorithms.is_distance_regular(G)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def intersection_array(G):
    G = to_undirected_graph(G)
    try:
        return algorithms.intersection_array(G)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e
    except NotDistanceRegular as e:
        raise NetworkXError(*e.args) from e


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def is_strongly_regular(G):
    G = to_undirected_graph(G)
    try:
        return algorithms.is_strongly_regular(G)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e
