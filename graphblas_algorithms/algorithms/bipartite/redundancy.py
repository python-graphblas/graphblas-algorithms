import numpy as np
from graphblas import Matrix, Vector
from graphblas.dtypes import INT64
from graphblas.semiring import plus_pair

from .cluster import _shared_neighbors

__all__ = ["node_redundancy"]


def node_redundancy(G, node_ids=None):
    """The share of the pairs of neighbors of each node that another node is joined to as well.

    A node with fewer than two neighbors has no value, nor do nodes not in `node_ids` if given.
    Self-loops are ignored.
    """
    n = len(G)
    A, degrees = G.get_properties("offdiag degrees-")
    degrees = degrees.to_dense(0)
    node_ids = np.arange(n) if node_ids is None else np.unique(node_ids).astype(np.int64)
    node_ids = node_ids[degrees[node_ids] > 1]
    degrees = degrees[node_ids]
    to_nodes = A[:, node_ids].new()
    # Two neighbors of v are both joined to another node if they share two nodes, v being one
    n_pairs = np.zeros(node_ids.size, np.int64)  # each pair is counted from both of its ends
    neighbors = np.unique(to_nodes.to_coo(columns=False, values=False)[0]).astype(np.int64)
    for ids, rows, cols, common in _shared_neighbors(G, neighbors):
        keep = (common > 1) & (ids[rows] != cols)
        joined = Matrix.from_coo(rows[keep], cols[keep], True, nrows=ids.size, ncols=n)
        pairs = plus_pair[INT64](joined @ to_nodes).new(mask=to_nodes[ids, :].new().S)
        n_pairs += pairs.reduce_columnwise().new().to_dense(0)
    result = n_pairs / (degrees * (degrees - 1))
    return Vector.from_coo(node_ids, result, size=n, name="node_redundancy")
