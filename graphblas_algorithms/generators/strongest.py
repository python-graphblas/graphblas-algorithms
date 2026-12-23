from operator import index

from graphblas import binary, select

from ..algorithms._helpers import as_graph, check_real
from ..algorithms.neighborhood import _largest

__all__ = ["strongest_neighbors"]


def strongest_neighbors(G, k):
    """The graph that keeps, for each node, its `k` edges of the greatest weight.

    This makes a graph where nearly everything is linked, such as one of correlations or of trade,
    small enough to look at or to find groups in, and every node keeps its best links however weak
    they are.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        A directed graph keeps the edges out of each node. Pass `G.reverse()` for those into it.
    k : int
        A node with fewer edges keeps them all. Of equal weights, it keeps those to the nodes of
        smallest row number.

    Returns
    -------
    Graph or DiGraph
        All nodes of `G`, with their labels, and the edges that are left, with their weights. An
        undirected edge is kept if it is among the `k` of either end, so a node can have more.

    Notes
    -----
    Self-loops and edges whose weight is NaN are left out. A weight below 0 is less than any other,
    so where only the size counts, pass `G.with_matrix(abs(G.matrix))`.
    """
    if index(k) < 1:
        raise ValueError(f"k must be at least 1; got {k}")
    G = as_graph(G)
    check_real(G._A, "The edge weights")
    A = select.offdiag(G._A).new()
    if A.dtype.np_type.kind == "f":
        A = select.valuele(A, float("inf")).new()  # false for NaN
    A = _largest(A, k)
    if not G.is_directed():
        A << binary.first(A | A.T)
    return G.subgraph_of(A)
