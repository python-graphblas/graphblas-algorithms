from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import _keys_by_id
from graphblas_algorithms.algorithms.exceptions import PointlessConcept
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run
from ..exception import NetworkXPointlessConcept

# The components come by their first node, which may differ from the order of NetworkX's
# depth-first walk, and the condensation numbers them in that order.
__all__ = [
    "condensation",
    "is_strongly_connected",
    "kosaraju_strongly_connected_components",
    "number_strongly_connected_components",
    "strongly_connected_components",
]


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


def _no_source(bound):
    if bound.get("source") is not None:
        # NetworkX dev keeps the walk to the nodes that reach `source`; 3.7 and earlier step
        # past them, so their sets depend on the order of the walk.
        return (
            "kosaraju_strongly_connected_components from a source differs between NetworkX "
            "versions; networkx serves it"
        )
    return None


@can_run(_no_source)
@not_implemented_for("undirected")
def kosaraju_strongly_connected_components(G, source=None):
    if (reason := _no_source({"source": source})) is not None:
        raise NotImplementedError(reason)
    G = to_directed_graph(G)
    yield from algorithms.strongly_connected_components(G)


def _no_scc(bound):
    if bound.get("scc") is not None:
        return "condensation numbers its own components; networkx serves a given `scc`"
    return None


@can_run(_no_scc)
@not_implemented_for("undirected")
def condensation(G, scc=None):
    """The condensation as a NetworkX DiGraph, which carries the `members` node attribute."""
    import networkx as nx

    if (reason := _no_scc({"scc": scc})) is not None:
        raise NotImplementedError(reason)
    G = to_directed_graph(G)
    members, number, edges = algorithms.condensation(G)
    C = nx.DiGraph()
    keys = G._cacheit("keys_by_id", _keys_by_id, G)[0]
    C.graph["mapping"] = dict(zip(keys.tolist(), number.tolist(), strict=True))
    C.add_nodes_from((i, {"members": component}) for i, component in enumerate(members))
    C.add_edges_from(edges.tolist())
    return C
