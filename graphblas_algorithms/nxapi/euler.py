import itertools

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import can_run
from .exception import NetworkXError, NetworkXPointlessConcept

__all__ = [
    "eulerian_circuit",
    "eulerian_path",
    "has_eulerian_path",
    "is_eulerian",
    "is_semieulerian",
]


def _answer(kernel, G, *args):
    try:
        return kernel(G, *args)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


def is_eulerian(G):
    return _answer(algorithms.is_eulerian, to_graph(G))


def _source_in_graph(name):
    # NetworkX looks a `source` it lacks up in a degree view, which raises KeyError (TypeError
    # if it is unhashable), unless the graph is Eulerian, which it answers first; the walks
    # raise NetworkXError, or TypeError, as they start.
    def rule(bound):
        source = bound["source"]
        if source is not None and source not in bound["G"]:
            return f"{name} with a `source` not in the graph is left to networkx"
        return None

    return rule


_has_path_rule = _source_in_graph("has_eulerian_path")


@can_run(_has_path_rule)
def has_eulerian_path(G, source=None):
    if (reason := _has_path_rule({"G": G, "source": source})) is not None:
        raise NotImplementedError(reason)
    return _answer(algorithms.has_eulerian_path, to_graph(G), source)


def _edges(kernel, G, source, message):
    """The walk's edges, as NetworkX's generator yields them; it raises as the first is read."""
    sid = None if source is None else G._key_to_id[source]
    walk = _answer(kernel, G, sid)
    if walk is None:
        raise NetworkXError(message)
    keys = [G.id_to_key[i] for i in walk]
    yield from itertools.pairwise(keys)


_circuit_rule = _source_in_graph("eulerian_circuit")


@can_run(_circuit_rule)
def eulerian_circuit(G, source=None, keys=False):
    """One Eulerian circuit from `source`, which need not be the one NetworkX walks.

    `keys` is for multigraphs, which are left to NetworkX.
    """
    if (reason := _circuit_rule({"G": G, "source": source})) is not None:
        raise NotImplementedError(reason)
    return _edges(algorithms.eulerian_circuit, to_graph(G), source, "G is not Eulerian.")


_path_rule = _source_in_graph("eulerian_path")


@can_run(_path_rule)
def eulerian_path(G, source=None, keys=False):
    """One Eulerian path from `source`, which need not be the one NetworkX walks.

    `keys` is for multigraphs, which are left to NetworkX.
    """
    if (reason := _path_rule({"G": G, "source": source})) is not None:
        raise NotImplementedError(reason)
    return _edges(algorithms.eulerian_path, to_graph(G), source, "Graph has no Eulerian paths.")


def is_semieulerian(G):
    return _answer(algorithms.is_semieulerian, to_graph(G))
