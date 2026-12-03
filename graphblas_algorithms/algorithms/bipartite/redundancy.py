"""Latapy's node redundancy: the share of a node's pairs of neighbors that meet elsewhere too."""

import numpy as np
from graphblas import Matrix, monoid
from graphblas.dtypes import INT64
from graphblas.semiring import plus_pair

from .basic import row_blocks

__all__ = ["node_redundancy"]


def node_redundancy(G, ids):
    """The redundancy of each node in `ids`, which holds no node twice, as a float64 array.

    Each node in `ids` needs two neighbors at least, and `G` no self-loops. Two neighbors `u`
    and `w` of `v` meet at a node other than `v` when they share two neighbors or more, so
    `M[u, w]` marks the pairs of nodes that share two, and `P[u, v]` counts, for a neighbor
    `u` of `v`, the other neighbors of `v` that `u` meets so. Its column sums count each pair
    of `v`'s neighbors twice, and they are divided by `d (d - 1)`, as NetworkX divides.
    """
    A = G._A
    n = len(G)
    degrees = G.get_property("degrees-").to_dense(fill_value=0, dtype=np.int64)
    asked = A[:, ids].new()
    neighbors = np.unique(asked.to_coo(values=False)[0])
    twice = np.zeros(len(ids), np.int64)
    for block in row_blocks(G, neighbors, degrees):
        shared = plus_pair[INT64](A[block, :].new() @ A).new()
        rows, cols, common = shared.to_coo()
        meet = (common >= 2) & (cols != block[rows])
        M = Matrix.from_coo(rows[meet], cols[meet], True, nrows=len(block), ncols=n)
        P = plus_pair[INT64](M @ asked).new(mask=asked[block, :].new().S)
        twice += P.reduce_columnwise(monoid.plus).new().to_dense(fill_value=0, dtype=np.int64)
    pairs = degrees[ids] * (degrees[ids] - 1)
    return twice / pairs
