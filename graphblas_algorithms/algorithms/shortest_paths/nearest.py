from typing import NamedTuple

import numpy as np
from graphblas import Vector, binary, dtypes, select

from graphblas_algorithms.classes.digraph import DiGraph

from .._bfs import walk
from .._helpers import as_graph, check_real
from ._hop_counts import equal_weight
from .weighted import _length_dtype, multi_source_bellman_ford_path_length, without_nan

__all__ = ["nearest_source"]


class NearestSource(NamedTuple):
    distance: Vector
    source: Vector


def nearest_source(G, sources, *, weighted=True):
    """Which of `sources` each node is nearest to, and how far away it is.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Distances run from a source to the node, along the direction of the edges. Pass `A.T` to
        measure from the node to a source.
    sources : list of nodes
    weighted : bool
        Whether a path is as long as the sum of its weights, which must not be negative, or as
        the number of its edges.

    Returns
    -------
    distance, source : Vector
        With no entry for a node that no source reaches. `source` holds row numbers, of one of
        the nearest sources where there are several;
        `G.vector_to_nodemap(source, values_are_keys=True)` gives their labels.
    """
    G = as_graph(G, values=weighted)
    sources = list(sources)  # which may be an iterator
    ids = np.unique(G.list_to_ids(sources))
    if not weighted:
        distance, parent = walk(G, ids, with_parent=True)
        return NearestSource(distance, _roots(parent))
    check_real(G._A, "The edge weights")
    if G.get_property("has_negative_edges-"):
        raise ValueError("nearest_source needs weights that are not negative")
    if G._A.dtype == dtypes.FP32:
        # Lengths may be added in FP64, and `_last_edges` must get the same sums.
        G = type(G)(G._A.dup(float), key_to_id=G._key_to_id)
    G = without_nan(G)
    if (weight := equal_weight(G)) is not None:
        dtype = _length_dtype(G, G.get_property("offdiag"))
        level, parent = walk(G, ids, with_parent=True)
        distance = binary.times[dtype](level, weight).new(name="distance")
    else:
        distance = multi_source_bellman_ford_path_length(G, sources)
        _, parent = walk(_last_edges(G, distance), ids, with_parent=True)
    return NearestSource(distance, _roots(parent))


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
