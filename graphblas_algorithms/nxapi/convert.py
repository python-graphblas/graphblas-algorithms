from collections.abc import Iterable, Sized
from itertools import chain

import numpy as np

from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import class_to_make, data_at_hand, make_graph, should_run
from .exception import NetworkXError

__all__ = [
    "from_dict_of_dicts",
    "from_dict_of_lists",
    "from_edgelist",
    "to_dict_of_lists",
    "to_edgelist",
]


def _as_dict(data):
    """The data of an edge, which may also be a view of a dict, or pairs."""
    if type(data) is dict:  # a copy of each would take longer than the rest
        return data
    if isinstance(data, Iterable) and not isinstance(data, Sized):
        # It may be an iterator, so leave it unread for NetworkX
        raise NotImplementedError(f"The data of an edge must be a dict; got {data!r}")
    try:
        return dict(data)
    except TypeError as exc:
        raise TypeError(
            f"The data of an edge must be a dict, such as {{'weight': 2.5}}; got {data!r}"
        ) from exc


def _sole_attribute(dicts):
    """The name and the values of the one attribute in `dicts`, the data of each edge."""
    names = set().union(*dicts)
    if len(names) > 1:
        raise NotImplementedError(
            "A GraphBLAS graph holds one value for each edge. Keep one of "
            f"{sorted(names, key=str)} in the data of the edges"
        )
    if not names:
        return None, None
    [name] = names
    if not all(dicts):
        raise NotImplementedError(
            f"Some edges have {name!r} and some have no data. Give it to all of them, or to none"
        )
    return name, [data[name] for data in dicts]


def _from_neighbors(cls, neighbors, name=None, values=None):
    """A graph from the list of neighbors of each node. The nodes that have a list come first."""
    targets = list(chain.from_iterable(neighbors.values()))
    labels = list(dict.fromkeys(chain(neighbors, targets)))
    key_to_id = dict(zip(labels, range(len(labels)), strict=True))
    sizes = np.fromiter(map(len, neighbors.values()), np.int64, len(neighbors))
    source = np.repeat(np.arange(len(neighbors)), sizes)
    target = np.fromiter(map(key_to_id.__getitem__, targets), np.int64, len(targets))
    return make_graph(cls.from_coo, source, target, values, weight=name, id_to_key=labels)


def from_dict_of_lists(d, create_using=None):
    cls = class_to_make(create_using)
    return _from_neighbors(cls, {node: list(neighbors) for node, neighbors in d.items()})


def from_dict_of_dicts(d, create_using=None, multigraph_input=False):
    cls = class_to_make(create_using)
    if multigraph_input:
        raise NotImplementedError(
            "`multigraph_input` is not supported: there are no parallel edges here"
        )
    dicts = [_as_dict(data) for neighbors in d.values() for data in neighbors.values()]
    return _from_neighbors(cls, d, *_sole_attribute(dicts))


def _from_edges(cls, edges):
    for edge in edges:
        if len(edge) not in (2, 3):
            raise NetworkXError(f"Edge tuple {edge} must be a 2-tuple or 3-tuple.")
    no_data = {}
    rows = (edge if len(edge) == 3 else (*edge, no_data) for edge in edges)
    source, target, data = zip(*rows, strict=True) if edges else ([], [], [])
    name, values = _sole_attribute(list(map(_as_dict, data)))
    return make_graph(cls.from_edges, source, target, values, weight=name)


def from_edgelist(edgelist, create_using=None):
    cls = class_to_make(create_using)
    if isinstance(edgelist, np.ndarray) and edgelist.ndim == 2 and edgelist.shape[1] == 2:
        return make_graph(cls.from_edges, *edgelist.T, None, weight=None)
    try:
        return _from_edges(cls, list(edgelist))
    except NotImplementedError as exc:
        if isinstance(edgelist, Sized):
            raise
        # NetworkX may go on to read an iterator, which has ended: a graph without edges
        raise ValueError(
            f"{exc}. For NetworkX to make the graph, pass a list of the edges"
        ) from exc


@should_run(data_at_hand)
def to_dict_of_lists(G, nodelist=None):
    G = to_graph(G)
    if nodelist is None:
        return {node: list(neighbors) for node, neighbors in G.adjacency()}
    nodelist = list(nodelist)  # an iterator can be read once
    nodes = set(nodelist)
    return {node: [nbr for nbr in G.neighbors(node) if nbr in nodes] for node in nodelist}


@should_run(data_at_hand)
def to_edgelist(G, nodelist=None):
    G = to_graph(G, weight=PRESERVE)
    return G.edges(nodelist, data=True)
