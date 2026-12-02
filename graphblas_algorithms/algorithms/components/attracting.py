import numpy as np
from graphblas import Vector, binary
from graphblas.semiring import max_second, min_second

from .._bfs import _adjacency
from . import _labels
from .strongly_connected import component_labels, is_strongly_connected

__all__ = ["attracting_components", "is_attracting_component", "number_attracting_components"]


def _left_by_an_edge(G, labels):
    """The labels of the components an edge leaves, ascending."""
    L = Vector.from_dense(labels)
    A = _adjacency(G)
    # A node has an edge out of its component when its out-neighbors' labels are not all its own.
    leaves = binary.lor(
        binary.ne(min_second(A @ L).new() & L) | binary.ne(max_second(A @ L).new() & L)
    ).new()
    ids, values = leaves.to_coo()
    return np.unique(labels[ids[values]])


def number_attracting_components(G):
    """The number of components no edge leaves."""
    labels = component_labels(G)
    if len(labels) == 0:
        return 0
    return _labels.count_roots(labels) - len(_left_by_an_edge(G, labels))


def attracting_components(G):
    """Yield the components no edge leaves as sets of node keys, by first node in `G`."""
    labels = component_labels(G)
    if len(labels) == 0:
        return
    number, _count = _labels.component_numbers(G, labels)
    left = set(number[_left_by_an_edge(G, labels)].tolist())
    for i, component in enumerate(_labels.node_sets(G, labels)):
        if i not in left:
            yield component


def is_attracting_component(G):
    """Whether `G` is a single attracting component, that is, strongly connected."""
    # NetworkX answers False for the null graph, where `is_strongly_connected` raises.
    return len(G) > 0 and is_strongly_connected(G)
