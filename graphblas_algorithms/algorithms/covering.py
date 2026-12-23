from collections.abc import Sized

import numpy as np
from graphblas import Vector
from graphblas.core.utils import output_type

from graphblas_algorithms.classes.graph import Graph

from ._helpers import as_graph
from .matching import as_pairs, other_ends

__all__ = ["is_edge_cover"]


def is_edge_cover(G, cover):
    """Whether every node of `G` is an end of one of the pairs in `cover`.

    `cover` holds pairs of labels, or is a graph, whose edges are the pairs. Or it has the rows of
    `G`: a Matrix with an entry for each pair, or a Vector with the row number of the other end at a
    node of each pair, as `maximal_matching` returns. As in NetworkX, they need not be edges of `G`.
    """
    G = as_graph(G)
    if output_type(cover) is Vector:
        return np.union1d(*other_ends(G, cover, "cover")).size == len(G)
    if isinstance(cover, Graph):
        covered = cover.vector_to_set(cover.get_property("total_degrees+"))
    else:
        covered = set()
        for pair in as_pairs(G, cover, "cover"):
            if isinstance(pair, str) or not isinstance(pair, Sized) or len(pair) != 2:
                raise ValueError(f"`cover` must hold pairs of labels; got {pair!r}")
            covered.update(pair)
    return all(node in covered for node in G)
