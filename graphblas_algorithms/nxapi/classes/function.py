from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import Graph

from .._utils import can_run, should_run

__all__ = [
    "get_node_attributes",
    "number_of_selfloops",
    "remove_node_attributes",
    "set_node_attributes",
]


def _native_only(bound):
    return None if isinstance(bound["G"], Graph) else "only a converted copy would be changed"


def _at_hand(bound):
    return "NetworkX reads the data where it is"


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


@should_run(lambda bound: "NetworkX finds the self-loops with one lookup per node")
def number_of_selfloops(G):
    G = to_graph(G)
    return algorithms.number_of_selfloops(G)
