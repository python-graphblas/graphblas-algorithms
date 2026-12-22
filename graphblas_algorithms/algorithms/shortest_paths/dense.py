import numpy as np
from graphblas import Matrix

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
    # With one positive weight the distances are edge counts times it, not sums, so adding an
    # edge may miss by rounding. An edge to a farther node is then always on a shortest path.
    is_counted = not is_weighted or _has_one_positive_weight(G)
    if not is_counted:
        weights = weights.astype(D.dtype.np_type)

    P = np.full((n, n), -1)
    for u in range(n):
        reached, distances = D[u, :].new().to_coo()
        d = np.zeros(n, distances.dtype)
        d[reached] = distances
        is_reached = np.zeros(n, bool)
        is_reached[reached] = True

        # Any edge on a shortest path will do if it comes from a strictly nearer node
        is_tight = is_reached[rows]
        is_nearer = is_tight & (d[rows] < d[cols])
        if not is_counted:
            is_tight &= d[rows] + weights == d[cols]
            is_nearer &= is_tight
        p = P[u]
        p[cols[is_nearer]] = rows[is_nearer]
        p[u] = u
        if (p[reached] < 0).any():
            # Weights of zero or less: walk from `u` so that the predecessors make no cycle
            p[:] = -1
            _walk(p, u, rows[is_tight], cols[is_tight])
            while (p[reached] < 0).any():
                # Rounding round a cycle of weight 0 left no such edge to these nodes. Of the
                # edges to them, take the one that comes closest.
                edges = np.flatnonzero((p[rows] >= 0) & (p[cols] < 0))
                edge = edges[np.nanargmin(d[rows[edges]] + weights[edges] - d[cols[edges]])]
                p[cols[edge]] = rows[edge]
                _walk(p, u, rows[is_tight], cols[is_tight])
        p[u] = -1
    loops = G.get_property("diag").to_coo(values=False)[0]
    P[loops, loops] = loops
    return Matrix.from_dense(P, missing_value=-1, name="floyd_warshall_pred"), D


def _has_one_positive_weight(G):
    return G.get_property("is_iso") and G.get_property("iso_value").get() > 0


def _walk(p, source, rows, cols):
    """Set `p` to each node's parent in a breadth-first walk of these edges from `source`."""
    p[source] = source
    while True:
        is_new = (p[rows] >= 0) & (p[cols] < 0)
        if not is_new.any():
            return
        p[cols[is_new]] = rows[is_new]
