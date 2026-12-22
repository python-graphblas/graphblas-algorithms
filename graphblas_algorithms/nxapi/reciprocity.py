from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run, nbunch_keys, should_run
from .exception import NetworkXError, NetworkXNotImplemented

__all__ = ["overall_reciprocity", "reciprocity"]


def _nodes_of_an_undirected_graph(bound):
    # The kernel by node is directed-only; NetworkX has its own answer to an undirected graph.
    if bound["nodes"] is not None and not bound["G"].is_directed():
        return "`nodes` of an undirected graph is not supported"
    return None


def _undirected(bound):
    if not bound["G"].is_directed():
        return "networkx answers an undirected graph at once"
    return None


@can_run(_nodes_of_an_undirected_graph)
@should_run(_undirected)
@not_implemented_for("multigraph")
def reciprocity(G, nodes=None):
    if nodes is None:
        return overall_reciprocity(G)
    if not G.is_directed():
        raise NetworkXNotImplemented("not implemented for undirected type")
    G = to_directed_graph(G, dtype=bool)
    if nodes in G:
        mask = G.list_to_mask([nodes])
        result = algorithms.reciprocity(G, mask=mask)
        rv = result.get(G._key_to_id[nodes])
        if rv is None:
            raise NetworkXError("Not defined for isolated nodes.")
        return rv
    keys = nbunch_keys(G, nodes)
    mask = G.list_to_mask(keys)
    result = algorithms.reciprocity(G, mask=mask)
    rv = G.vector_to_nodemap(result, mask=mask)
    # an isolated node has no entry, and NetworkX reports None for it
    return {node: rv.get(node) for node in keys}


@should_run(_undirected)
@not_implemented_for("multigraph")
def overall_reciprocity(G):
    if not G.is_directed():
        G = to_graph(G)
        if not G._A.nvals:
            raise NetworkXError("Not defined for empty graphs")
        return 0.0  # no edge has a second one back, as NetworkX counts them
    G = to_directed_graph(G, dtype=bool)
    try:
        return algorithms.overall_reciprocity(G)
    except algorithms.exceptions.EmptyGraphError as e:
        raise NetworkXError("Not defined for empty graphs") from e
