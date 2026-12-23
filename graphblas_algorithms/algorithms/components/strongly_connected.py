from itertools import compress
from typing import NamedTuple

import numpy as np
from graphblas import Matrix, Vector, binary, monoid

from graphblas_algorithms.classes import DiGraph

from .._helpers import as_graph
from ..dag import topological_generations
from ..exceptions import PointlessConcept
from . import _labels

__all__ = [
    "attracting_components",
    "condensation",
    "is_attracting_component",
    "is_semiconnected",
    "is_strongly_connected",
    "number_attracting_components",
    "number_strongly_connected_components",
    "strongly_connected_components",
]


def is_strongly_connected(G):
    """Whether every node of this directed graph reaches every other."""
    G = as_graph(G)
    n = len(G)
    if n == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    if n > 1 and (
        # A node with no edge out, or none in, is a component of its own.
        G.get_property("row_degrees-").nvals < n
        or G.get_property("column_degrees-").nvals < n
    ):
        return False
    return number_strongly_connected_components(G) == 1


def number_strongly_connected_components(G):
    """The number of strongly connected components of a directed graph.

    They are the largest groups in which every node reaches every other. A node on no cycle is one
    by itself.
    """
    G = as_graph(G)
    return _labels.count_roots(_labels.strong_component_labels(G._A))


def strongly_connected_components(G):
    """Yield `G`'s strongly connected components as sets of labels, by smallest row number.

    Examples
    --------
    With one-way streets, the places from which you can get to each other and back:

    >>> import graphblas_algorithms as ga
    >>> start, end = ["home", "shop", "park", "park"], ["shop", "park", "home", "lake"]
    >>> streets = ga.DiGraph.from_edges(start, end)
    >>> [sorted(places) for places in ga.strongly_connected_components(streets)]
    [['home', 'park', 'shop'], ['lake']]
    """
    G = as_graph(G)
    yield from _labels.node_sets(G, _labels.strong_component_labels(G._A))


class Condensation(NamedTuple):
    graph: DiGraph
    component: Vector


def _edges_between(G, number):
    """The component numbers at the two ends of each edge that joins two components."""
    rows, cols, _ = G._A.to_coo(values=False)
    tails, heads = number[rows], number[cols]
    between = tails != heads
    return tails[between], heads[between]


def condensation(G, number=None):
    """The graph of the strongly connected components, and the component of each node.

    Parameters
    ----------
    G : DiGraph or Matrix
    number : array, optional
        The number of each node's component, to give them other numbers than from 0 in the order of
        their first nodes.

    Returns
    -------
    graph : DiGraph
        The nodes are the numbers of the components, and the weight of an edge is how many edges go
        from one component to the other. It has no cycle.
    component : Vector
        The number of each node's component.
    """
    G = as_graph(G)
    if number is None:
        number, count = _labels.component_numbers(_labels.strong_component_labels(G._A))
    else:
        count = int(number.max(initial=-1)) + 1
    tails, heads = _edges_between(G, number)
    ones = np.ones(len(tails), np.int64)
    C = Matrix.from_coo(tails, heads, ones, nrows=count, ncols=count, dup_op=binary.plus)
    return Condensation(DiGraph(C), Vector.from_dense(number, name="component"))


def is_semiconnected(G):
    """Whether of every two nodes at least one reaches the other."""
    G = as_graph(G)
    if len(G) == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    C, _ = condensation(G)
    # True when one path passes through every component, which gives each its own generation.
    generation = topological_generations(C)
    return generation.reduce(monoid.max).get() == len(C) - 1


def _is_attracting(G, labels):
    """Whether each component, by number, has no edge that leaves it."""
    number, count = _labels.component_numbers(labels)
    attracting = np.ones(count, bool)
    attracting[_edges_between(G, number)[0]] = False
    return attracting


def attracting_components(G):
    """Yield the node sets of the strongly connected components that no edge leaves."""
    G = as_graph(G)
    labels = _labels.strong_component_labels(G._A)
    yield from compress(_labels.node_sets(G, labels), _is_attracting(G, labels).tolist())


def number_attracting_components(G):
    """How many strongly connected components no edge leaves.

    A random walk ends up in one of them.
    """
    G = as_graph(G)
    labels = _labels.strong_component_labels(G._A)
    return int(np.count_nonzero(_is_attracting(G, labels)))


def is_attracting_component(G):
    """Whether `G` is a single attracting component, which is to say strongly connected."""
    G = as_graph(G)
    return len(G) > 0 and is_strongly_connected(G)
