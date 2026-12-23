from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import Graph

from .._utils import can_run, should_run
from ..exception import NetworkXError

__all__ = [
    "get_edge_attributes",
    "get_node_attributes",
    "is_empty",
    "is_negatively_weighted",
    "is_weighted",
    "number_of_selfloops",
    "remove_node_attributes",
    "set_node_attributes",
]


def _native_only(bound):
    return None if isinstance(bound["G"], Graph) else "only a converted copy would be changed"


def _at_hand(bound):
    return "NetworkX reads the data where it is"


@should_run(_at_hand)
def get_edge_attributes(G, name, default=None):
    G = to_graph(G, weight=PRESERVE)
    if name is not None and name == G._weight:  # None: an unweighted graph
        return {(u, v): value for u, v, value in G.edges(data=name)}
    return {} if default is None else dict.fromkeys(G.edges(), default)


@should_run(_at_hand)
def get_node_attributes(G, name, default=None):
    column = G._node_attrs.get(name, {})
    if default is None:
        return dict(column)
    return {node: column.get(node, default) for node in G}


@can_run(_native_only)
def set_node_attributes(G, values, name=None):
    if name is None:  # {node: {attribute: value}}
        for node, data in values.items():
            if node in G:
                for key, value in data.items():
                    G._node_attrs.setdefault(key, {})[node] = value
        return
    if hasattr(values, "items"):
        column = {node: value for node, value in values.items() if node in G}
    else:
        column = dict.fromkeys(G, values)
    G._node_attrs.setdefault(name, {}).update(column)


@can_run(_native_only)
def remove_node_attributes(G, *attr_names, nbunch=None):
    for name in attr_names:
        if nbunch is None:
            G._node_attrs.pop(name, None)
        else:
            column = G._node_attrs.get(name, {})
            for node in nbunch:
                column.pop(node, None)


def _check_edge(G, edge):
    if not G.has_edge(*edge):
        raise NetworkXError(f"Edge {edge!r} does not exist.")


@should_run(_at_hand)
def is_empty(G):
    return not to_graph(G)._A.nvals


@should_run(_at_hand)
def is_weighted(G, edge=None, weight="weight"):
    if not isinstance(G, Graph):
        import networkx as nx

        return nx.is_weighted.orig_func(G, edge, weight)
    if edge is not None:
        _check_edge(G, edge)
    elif not G._A.nvals:
        return False
    return weight is not None and weight == G._weight


@should_run(_at_hand)
def is_negatively_weighted(G, edge=None, weight="weight"):
    G = to_graph(G, weight=weight)
    if edge is not None:
        _check_edge(G, edge)
    if weight is None or weight != G._weight:  # no edge has the attribute
        return False
    if edge is not None:
        u, v = edge
        return G._A.get(G._key_to_id[u], G._key_to_id[v]) < 0
    return G.get_property("has_negative_edges+")


@should_run(lambda bound: "NetworkX finds the self-loops with one lookup per node")
def number_of_selfloops(G):
    G = to_graph(G)
    return algorithms.number_of_selfloops(G)
