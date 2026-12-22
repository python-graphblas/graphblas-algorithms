from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run, nbunch_keys
from .exception import NetworkXError

__all__ = ["overall_reciprocity", "reciprocity"]


def _directed_only(bound):
    # The kernel is directed-only, and NetworkX answers an undirected graph.
    if not bound["G"].is_directed():
        return "reciprocity is directed-only here; networkx serves the undirected case"
    return None


# Stacked, because `not_implemented_for(a, b)` refuses only a graph that is both.
@can_run(_directed_only)
@not_implemented_for("undirected")
@not_implemented_for("multigraph")
def reciprocity(G, nodes=None):
    if nodes is None:
        return overall_reciprocity(G)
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


@can_run(_directed_only)
@not_implemented_for("undirected")
@not_implemented_for("multigraph")
def overall_reciprocity(G):
    G = to_directed_graph(G, dtype=bool)
    try:
        return algorithms.overall_reciprocity(G)
    except algorithms.exceptions.EmptyGraphError as e:
        raise NetworkXError("Not defined for empty graphs") from e
