import numpy as np

from graphblas_algorithms.linalg.graphmatrix import adjacency_matrix

from .._helpers import as_graph
from ..components.connected import is_connected
from ..components.weakly_connected import is_weakly_connected
from ..exceptions import PointlessConcept

__all__ = ["number_of_spanning_trees"]


def number_of_spanning_trees(G, *, root=None, weighted=False):
    """How many spanning trees an undirected graph has, as a float.

    For a directed graph, how many spanning arborescences grow from the node labeled `root`. With
    `weighted`, each tree counts as the product of its edges' weights. It is a determinant
    (Kirchhoff's theorem) of a dense matrix, with `n**2` entries for `n` nodes, so this is for small
    graphs, and large counts are rounded. It loses digits where the weights are of very different
    sizes, and all of them if one is about 1e16 times another. A graph that is not connected
    (weakly, if directed) has 0. Raises PointlessConcept if it has no nodes, and ValueError if a
    weight is NaN or infinite.
    """
    G = as_graph(G)
    if len(G) == 0:
        raise PointlessConcept("Graph G must contain at least one node.")
    if G.is_directed() and root is None:
        raise ValueError("`root` must be provided when G is directed")
    if not (is_weakly_connected(G) if G.is_directed() else is_connected(G)):
        return 0
    A = adjacency_matrix(G, weighted=weighted, dtype=float).to_dense(0)
    if weighted and not np.isfinite(A).all():  # the determinant could be anything, even 0
        raise ValueError("The edge weights must be finite")
    L = np.diag(A.sum(axis=0)) - A
    skip = G._key_to_id[root] if G.is_directed() else 0
    return float(np.linalg.det(np.delete(np.delete(L, skip, 0), skip, 1)))
