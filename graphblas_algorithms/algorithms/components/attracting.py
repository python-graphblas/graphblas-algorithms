import numpy as np
from graphblas import Vector, binary
from graphblas.semiring import max_second, min_second

from .._bfs import _adjacency
from . import _labels
from .strongly_connected import component_labels, is_strongly_connected

__all__ = ["is_attracting_component", "number_attracting_components"]


def number_attracting_components(G):
    """The number of components no edge leaves."""
    labels = component_labels(G)
    if len(labels) == 0:
        return 0
    L = Vector.from_dense(labels)
    A = _adjacency(G)
    # A node has an edge out of its component when its out-neighbors' labels are not all its own.
    leaves = binary.lor(
        binary.ne(min_second(A @ L).new() & L) | binary.ne(max_second(A @ L).new() & L)
    ).new()
    ids, values = leaves.to_coo()
    left_by_an_edge = np.unique(labels[ids[values]])
    return _labels.count_roots(labels) - len(left_by_an_edge)


def is_attracting_component(G):
    """Whether `G` is a single attracting component, that is, strongly connected."""
    # NetworkX answers False for the null graph, where `is_strongly_connected` raises.
    return len(G) > 0 and is_strongly_connected(G)
