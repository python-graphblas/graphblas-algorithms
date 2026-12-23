from typing import NamedTuple

import numpy as np
from graphblas import Vector, binary, select

from graphblas_algorithms.classes.digraph import DiGraph

from .._bfs import walk
from .._helpers import as_graph, check_real
from ._lengths import equal_weight, length_dtype, without_nan
from .weighted import _bellman_ford_path_length, _search

__all__ = ["nearest_source"]


class NearestSource(NamedTuple):
    distance: Vector
    source: Vector


def nearest_source(G, sources, *, weighted=True):
    """Which of `sources` each node is nearest to, and how far away it is.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Distances run from a source to the node, along the direction of the edges. Pass
        `G.reverse()`, or `A.T` for a Matrix, to measure from the node to a source.
    sources : list of labels or Vector
        A Vector stands for the nodes that have a value in it, whatever the value; only False
        leaves a node out.
    weighted : bool
        The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer
        link, pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations. With
        negative weights, another source can be the nearest to a source.

    Returns
    -------
    distance, source : Vector
        With no entry for a node that no source reaches. `source` holds row numbers, of one of
        the nearest sources where there are several;
        `G.vector_to_dict(source, values_are_keys=True)` gives their labels.

    Raises
    ------
    Unbounded
        If a negative cycle can be reached.
    """
    G = as_graph(G)
    distance, parent = nearest_and_parents(G, np.unique(G.list_to_ids(sources)), weighted)
    return NearestSource(distance, _roots(parent))


def nearest_and_parents(G, ids, weighted):
    """The distance of each node from the nearest of `ids`, and the node before it on the way.

    One of `ids` is its own parent, unless negative weights make another nearer.
    """
    if not weighted:
        distance, parent = walk(G, ids, with_parent=True)
        distance.name = "distance"
        return distance, parent
    check_real(G._A, "The edge weights")
    G = without_nan(G)
    if (weight := equal_weight(G)) is not None:
        dtype = length_dtype(G, G.get_property("offdiag"))
        level, parent = walk(G, ids, with_parent=True)
        distance = binary.times[dtype](level, weight).new(name="distance")
    elif G.get_property("has_negative_edges-"):
        lengths, parents = _search(G, ids)
        reached = np.flatnonzero(parents >= 0)
        distance = Vector.from_coo(reached, lengths[reached], size=len(G), name="distance")
        parent = Vector.from_coo(reached, parents[reached], size=len(G))
    else:
        distance = _bellman_ford_path_length(G, ids, name="distance")
        _, parent = walk(_last_edges(G, distance), ids, with_parent=True)
    return distance, parent


def _last_edges(G, distance):
    """The graph of the edges that end a shortest path, where distance[i] + A[i, j] is j's."""
    lengths = binary.plus[distance.dtype](distance & G.get_property("offdiag")).new()
    return DiGraph(select.valueeq(binary.eq(lengths & distance), True).new())


def _roots(parent):
    """The root of each node's tree. Each step doubles how far up a node looks."""
    ids, above = parent.to_coo()
    roots = np.empty(parent.size, above.dtype)
    roots[ids] = above
    while ((higher := roots[above]) != above).any():
        roots[ids] = above = higher
    return Vector.from_coo(ids, above, size=parent.size, name="source")
