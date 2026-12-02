from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import can_run
from .exception import NetworkXPointlessConcept

__all__ = ["has_eulerian_path", "is_eulerian", "is_semieulerian"]


def _answer(kernel, G, *args):
    try:
        return kernel(G, *args)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


def is_eulerian(G):
    return _answer(algorithms.is_eulerian, to_graph(G))


def _source_in_graph(bound):
    # NetworkX looks a `source` it lacks up in a degree view, which raises KeyError (TypeError
    # if it is unhashable), unless the graph is Eulerian, which it answers first.
    source = bound["source"]
    if source is not None and source not in bound["G"]:
        return "has_eulerian_path with a `source` not in the graph is left to networkx"
    return None


@can_run(_source_in_graph)
def has_eulerian_path(G, source=None):
    if (reason := _source_in_graph({"G": G, "source": source})) is not None:
        raise NotImplementedError(reason)
    return _answer(algorithms.has_eulerian_path, to_graph(G), source)


def is_semieulerian(G):
    return _answer(algorithms.is_semieulerian, to_graph(G))
