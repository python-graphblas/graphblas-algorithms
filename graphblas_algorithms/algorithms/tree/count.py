import math

import numpy as np
from graphblas import monoid, select

from graphblas_algorithms.classes.digraph import DiGraph
from graphblas_algorithms.linalg.graphmatrix import adjacency_matrix

from .._bfs import walk
from .._chunks import check_dense
from .._elimination import take_out_nodes
from .._helpers import as_graph, to_array
from ..components.weakly_connected import is_weakly_connected
from ..exceptions import PointlessConcept

__all__ = ["number_of_spanning_trees"]


def number_of_spanning_trees(G, *, root=None, weighted=False):
    """How many spanning trees an undirected graph has, as a float.

    For a directed graph, how many spanning arborescences grow from the node labeled `root`. With
    `weighted`, each tree counts as the product of its edges' weights, so with negative weights some
    trees can cancel others. A graph that is not connected (weakly, if directed) has 0.

    It is a determinant (Kirchhoff's theorem) of a dense matrix, with `n**2` entries for `n` nodes,
    so this is for small graphs. Large counts are rounded, and infinity if a float cannot hold them.
    If any weight is negative, the result may have few digits that are right, or none, where the
    weights are of very different sizes or `G` is directed.

    Raises PointlessConcept if the graph has no nodes, and ValueError if a weight is NaN or
    infinite.
    """
    G = as_graph(G)
    if len(G) == 0:
        raise PointlessConcept("Graph G must contain at least one node.")
    if G.is_directed() and root is None:
        raise ValueError("`root` must be provided when G is directed")
    first = G._key_to_id[root] if G.is_directed() else 0
    if not is_weakly_connected(G):
        return 0
    n = len(G)
    A = adjacency_matrix(G, weighted=weighted, dtype=float)
    A << select.valuene(A, 0)
    totals = A.reduce_columnwise(monoid.plus).new().to_dense(0)
    if not np.isfinite(totals).all():
        raise ValueError("The edge weights must be finite, and so must their sum at each node")
    if A.reduce_scalar(monoid.min).new().get(0) < 0:
        check_dense(n, n, 32)  # as measured
        L = np.diag(totals) - to_array(A)
        return float(np.linalg.det(np.delete(np.delete(L, first, 0), first, 1)))
    level = walk(DiGraph(A), [first])[0]
    if level.nvals < n:
        return 0.0
    # From the root on, each node has an edge from one before it, so no sum is too small for a float
    order = np.argsort(level.to_dense(), kind="stable")
    result, exponent = 1.0, 0
    # The sums, of the weights to each node, are the pivots of that determinant
    for total in take_out_nodes(to_array(A[order, order].new().T.new())).tolist():
        result, more = math.frexp(result * total)
        exponent += more
    try:
        return math.ldexp(result, exponent)
    except OverflowError:
        return math.inf
