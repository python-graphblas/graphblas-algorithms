import numpy as np
from graphblas import Vector
from graphblas.core.utils import output_type

from ._helpers import as_graph
from .matching import other_ends

__all__ = ["is_edge_cover"]


def is_edge_cover(G, cover):
    """Whether every node of `G` is an end of one of the pairs in `cover`.

    `cover` holds pairs of labels, or is a Vector with the row number of the other end at a node of
    each pair, as `maximal_matching` returns. As in NetworkX, they need not be edges of `G`.
    """
    G = as_graph(G)
    if output_type(cover) is Vector:
        return np.union1d(*other_ends(G, cover, "cover")).size == len(G)
    covered = {node for edge in cover for node in edge}
    return all(node in covered for node in G)
