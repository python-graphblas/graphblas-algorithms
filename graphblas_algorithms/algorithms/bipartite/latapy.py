"""Latapy's bipartite clustering: each node's overlaps with the nodes two steps away."""

import numpy as np
from graphblas.dtypes import INT64
from graphblas.semiring import plus_pair

from .basic import row_blocks

__all__ = ["latapy_clustering"]


def latapy_clustering(G, ids, mode):
    """The clustering of each node in `ids`, which holds no node twice, as a float64 array.

    `G` must be bipartite, so the nodes two steps from `v` are the nodes other than `v` that
    share a neighbor with it. Each such `u` adds the neighbors they share over the size of the
    union of their neighbors ("dot"), the smaller of their degrees ("min") or the larger
    ("max"): one division each, as NetworkX's. The terms are added in the order of `u`'s id,
    and their sum is divided by their number.
    """
    A = G._A
    degrees = G.get_property("degrees-").to_dense(fill_value=0, dtype=np.int64)
    result = np.zeros(len(ids), np.float64)
    done = 0
    for block in row_blocks(G, ids, degrees):
        size = len(block)
        shared = plus_pair[INT64](A[block, :].new() @ A).new()
        rows, cols, common = shared.to_coo()
        others = cols != block[rows]  # each node shares its whole neighborhood with itself
        rows, cols, common = rows[others], cols[others], common[others]
        mine, theirs = degrees[block[rows]], degrees[cols]
        if mode == "dot":
            sizes = mine + theirs - common
        elif mode == "min":
            sizes = np.minimum(mine, theirs)
        else:
            sizes = np.maximum(mine, theirs)
        sums = np.bincount(rows, weights=common / sizes, minlength=size)
        counts = np.bincount(rows, minlength=size)
        np.divide(sums, counts, out=result[done : done + size], where=counts > 0)
        done += size
    return result
