import numpy as np
from graphblas import agg

__all__ = ["rich_club_coefficient"]


def rich_club_coefficient(G):
    """`{k: 2 * E_k / (N_k * (N_k - 1))}` for k = 0, 1, ... while `N_k` is at least 2.

    `N_k` is the number of nodes of degree above k, and `E_k` the number of edges among them:
    an edge counts while k is below the lower degree of its two ends. So a histogram of the
    degrees and one of each edge's lower end degree give every `N_k` and `E_k` by suffix sums.
    `G` is undirected without self-loops; its values are not read. This is NetworkX's
    coefficient before its random normalization.
    """
    A = G._A
    if A.nvals == 0:
        return {}
    degrees = A.reduce_rowwise(agg.count).new().to_dense(fill_value=0).astype(np.int64)
    # `above[k]` is N_k; it does not increase, so the k with N_k >= 2 come first
    above = len(G) - np.cumsum(np.bincount(degrees))
    K = int(np.count_nonzero(above >= 2))
    rows, columns, _ = G.get_property("U-").to_coo(values=False)
    lower = np.minimum(degrees[rows], degrees[columns])
    among = len(lower) - np.cumsum(np.bincount(lower, minlength=K))[:K]
    above = above[:K]
    # exact integers up to 2**53, so each value is the correctly rounded quotient, as NetworkX's
    rc = 2 * among / (above * (above - 1))
    return dict(zip(range(K), rc.tolist(), strict=True))
