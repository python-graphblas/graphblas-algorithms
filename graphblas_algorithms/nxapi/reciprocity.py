from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_directed_graph, to_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import nbunch_keys
from .exception import NetworkXError

__all__ = ["overall_reciprocity", "reciprocity"]


def _class_name(G):
    """The name of the class of the caller's graph, which `from_networkx` records."""
    return getattr(G, "_networkx_class_name", None) or type(G).__name__


def _undirected_reciprocity(G, nodes, cls):
    """NetworkX's answers for an undirected graph, which its code meets as a directed one.

    The overall reciprocity is 0.0, as no edge is lost making the graph undirected. For nodes,
    NetworkX asks the first node it has for its predecessors, which an undirected graph lacks;
    its error names the class of the caller's graph, `cls`.
    """
    if nodes is None:
        if G._A.nvals == 0:
            raise NetworkXError("Not defined for empty graphs")
        return 0.0
    if nodes in G:
        found = True
    else:
        try:
            iterator = iter(nodes)
        except TypeError:
            raise NetworkXError(f"Node {nodes} is not in the graph.") from None
        found = False
        for node in iterator:
            try:
                found = node in G._key_to_id
            except TypeError:
                raise NetworkXError(
                    f"Node {node} in sequence nbunch is not a valid node."
                ) from None
            if found:
                break
    if found:
        raise AttributeError(f"'{cls}' object has no attribute 'predecessors'")
    return {}


# NetworkX's decorator: one call with two types refuses only a graph that is both.
@not_implemented_for("undirected", "multigraph")
def reciprocity(G, nodes=None):
    if not G.is_directed():
        return _undirected_reciprocity(to_graph(G, dtype=bool), nodes, _class_name(G))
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


@not_implemented_for("undirected", "multigraph")
def overall_reciprocity(G):
    if not G.is_directed():
        return _undirected_reciprocity(to_graph(G, dtype=bool), None, _class_name(G))
    G = to_directed_graph(G, dtype=bool)
    try:
        return algorithms.overall_reciprocity(G)
    except algorithms.exceptions.EmptyGraphError as e:
        raise NetworkXError("Not defined for empty graphs") from e
