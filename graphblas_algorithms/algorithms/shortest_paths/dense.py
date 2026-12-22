import numpy as np
from graphblas import Matrix

from ._parents import find_parents
from .unweighted import all_pairs_shortest_path_length
from .weighted import bellman_ford_path_lengths

__all__ = ["floyd_warshall", "floyd_warshall_predecessor_and_distance"]


def floyd_warshall(G, is_weighted=False, *, dtype=None):
    """The distance between every pair of nodes; a pair with no path has no entry.

    Batched Bellman-Ford or breadth-first search finds them. The Floyd-Warshall algorithm needs
    a Python step and an update of the whole matrix for every node, and is many times slower.

    `dtype` is the distances' dtype, as in `bellman_ford_path_lengths`.
    """
    if is_weighted:
        return bellman_ford_path_lengths(G, dtype=dtype)
    return all_pairs_shortest_path_length(G)


def floyd_warshall_predecessor_and_distance(G, is_weighted=False):
    """The predecessors and the distances between every pair of nodes.

    `P[u, v]` is the node before `v` on a shortest path from `u`. As in NetworkX, `P[u, u]` is
    `u` if `u` has a self-loop, and is missing otherwise.
    """
    D = floyd_warshall(G, is_weighted)
    n = D.nrows
    rows, cols, weights = G.get_property("offdiag").to_coo()
    is_counted = not is_weighted or _has_one_positive_weight(G)
    if not is_counted:
        weights = weights.astype(D.dtype.np_type)

    P = np.empty((n, n), int)
    for u in range(n):
        ids, lengths = D[u, :].new().to_coo()
        d = np.zeros(n, lengths.dtype)
        d[ids] = lengths
        reached = np.zeros(n, bool)
        reached[ids] = True
        P[u] = find_parents((rows, cols, weights), d, reached, np.array([u]), is_counted=is_counted)
        P[u, u] = -1
    loops = G.get_property("diag").to_coo(values=False)[0]
    P[loops, loops] = loops
    return Matrix.from_dense(P, missing_value=-1, name="floyd_warshall_pred"), D


def _has_one_positive_weight(G):
    return G.get_property("is_iso") and G.get_property("iso_value").get() > 0
