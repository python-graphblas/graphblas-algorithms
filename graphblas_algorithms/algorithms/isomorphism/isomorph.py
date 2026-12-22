import numpy as np

from .._helpers import undirected_degrees
from ..cluster import triangles

__all__ = [
    "fast_could_be_isomorphic",
    "faster_could_be_isomorphic",
]


def _degrees(G):
    """Every node's degree, a self-loop counted at both of its ends, as a NumPy array."""
    if G.is_directed():
        degrees = G.get_property("total_degrees+")
    else:
        degrees = undirected_degrees(G)
    return degrees.to_dense(0)


def fast_could_be_isomorphic(G1, G2):
    """Whether two undirected graphs have the same pairs of degree and triangles at their nodes."""
    if len(G1) != len(G2):
        return False
    pairs = [
        np.sort(_degrees(G) + 1j * triangles(G).to_dense(0))  # sorted by degree, then triangles
        for G in (G1, G2)
    ]
    return np.array_equal(*pairs)


def faster_could_be_isomorphic(G1, G2):
    """Whether two graphs have the same degrees."""
    if len(G1) != len(G2):
        return False
    return np.array_equal(np.sort(_degrees(G1)), np.sort(_degrees(G2)))
