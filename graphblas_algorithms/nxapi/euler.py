from itertools import pairwise

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import NoPath, PointlessConcept
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import often_stops_early, should_run
from .exception import NetworkXError, NetworkXPointlessConcept

__all__ = [
    "eulerian_circuit",
    "eulerian_path",
    "has_eulerian_path",
    "is_eulerian",
    "is_semieulerian",
]


def _call(func, G, *args):
    try:
        return func(G, *args)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


@should_run(often_stops_early)
def is_eulerian(G):
    return _call(algorithms.is_eulerian, to_graph(G))


@should_run(often_stops_early)
def has_eulerian_path(G, source=None):
    return _call(algorithms.has_eulerian_path, to_graph(G), source)


@should_run(often_stops_early)
def is_semieulerian(G):
    return _call(algorithms.is_semieulerian, to_graph(G))


def _edges(func, G, source):
    try:
        walk = _call(func, G, source)
    except NoPath as e:
        raise NetworkXError(*e.args) from e
    except KeyError:
        raise NetworkXError(f"Node {source} is not in the graph.") from None
    yield from pairwise(G.list_to_keys(walk.to_dense().tolist()))


# `keys` is for multigraphs, which are not supported


def eulerian_circuit(G, source=None, keys=False):
    return _edges(algorithms.eulerian_circuit, to_graph(G), source)


def eulerian_path(G, source=None, keys=False):
    return _edges(algorithms.eulerian_path, to_graph(G), source)
