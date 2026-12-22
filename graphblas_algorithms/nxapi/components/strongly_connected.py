import numpy as np
from graphblas import unary

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.digraph import DiGraph, to_directed_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import often_stops_early, should_run, unsupported
from ..exception import NetworkXPointlessConcept

__all__ = [
    "condensation",
    "is_strongly_connected",
    "kosaraju_strongly_connected_components",
    "number_strongly_connected_components",
    "strongly_connected_components",
]


@not_implemented_for("undirected")
def condensation(G, scc=None):
    G = to_directed_graph(G)
    members = dict(enumerate(algorithms.strongly_connected_components(G) if scc is None else scc))
    mapping = {node: i for i, component in members.items() for node in component}
    number = np.array([mapping[node] for node in G.keys_by_id()], np.int64)
    A, _ = algorithms.condensation(G, number)
    rv = DiGraph(unary.one(A).new(), weight=None)
    rv.graph["mapping"] = mapping
    rv._node_attrs["members"] = members
    return rv


@should_run(often_stops_early)
@not_implemented_for("undirected")
def is_strongly_connected(G):
    G = to_directed_graph(G)
    try:
        return algorithms.is_strongly_connected(G)
    except PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e


@not_implemented_for("undirected")
def number_strongly_connected_components(G):
    G = to_directed_graph(G)
    return algorithms.number_strongly_connected_components(G)


@not_implemented_for("undirected")
def strongly_connected_components(G):
    G = to_directed_graph(G)
    yield from algorithms.strongly_connected_components(G)


# With `source`, NetworkX 3.7 and earlier give sets that depend on the order of the walk.
@unsupported("source")
@not_implemented_for("undirected")
def kosaraju_strongly_connected_components(G, source=None):
    G = to_directed_graph(G)
    yield from algorithms.strongly_connected_components(G)
