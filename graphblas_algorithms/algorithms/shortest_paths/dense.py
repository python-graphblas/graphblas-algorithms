from typing import NamedTuple

import numpy as np
from graphblas import Matrix

from .._helpers import as_graph
from ._hop_counts import equal_weight
from ._parents import find_parents
from .distances import shortest_path_lengths

__all__ = ["floyd_warshall_predecessor_and_distance"]


class PredecessorAndDistance(NamedTuple):
    predecessor: Matrix
    distance: Matrix


def floyd_warshall_predecessor_and_distance(G, *, weighted=True):
    """The last step of a shortest path between every pair of nodes, and how long the path is.

    `distance` is what `shortest_path_lengths(G, weighted=weighted)` returns. `predecessor` has the
    row number of the node before `v` on a shortest path from `u` in row `u` and column `v`, and
    `G.matrix_to_nodenodemap(predecessor, values_are_keys=True)` gives the labels. As in NetworkX,
    the one for `u` and `u` is `u` itself if there is a self-loop, and missing otherwise.

    This is for small graphs, as both have an entry for every pair of nodes.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G)
    D = shortest_path_lengths(G, weighted=weighted)
    n = D.nrows
    rows, cols, weights = G.get_property("offdiag").to_coo()
    is_counted = not weighted or equal_weight(G) is not None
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
    P = Matrix.from_dense(P, missing_value=-1, name="predecessor")
    return PredecessorAndDistance(P, D)
