import numpy as np
from graphblas import Matrix, Vector, binary
from graphblas.dtypes import INT64
from graphblas.semiring import plus_pair

from .._helpers import as_graph, axb_options
from ..cluster import _offdiag_transpose
from .cluster import _shared_neighbors

__all__ = ["node_redundancy"]


def _count_pairs(ids, rows, cols, nodes):
    """For each column of `nodes`, how many of the pairs `(ids[rows], cols)` it has both ends of."""
    pairs = Matrix.from_coo(rows, cols, True, nrows=ids.size, ncols=nodes.nrows)
    mask = nodes[ids, :].new().S
    count = plus_pair[INT64](pairs @ nodes).new(mask=mask, **axb_options(mask))
    return count.reduce_columnwise().new().to_dense(0)


def node_redundancy(G, nodes=None):
    """The share of the pairs of neighbors of each node that another node is joined to as well.

    A node with fewer than two neighbors has no value. `nodes`, a list of labels or a Vector, says
    which nodes to look at, by default all; the others have no value either. Self-loops are ignored.
    In a directed graph the neighbors of a node are its successors, and the other node has to be a
    successor of both.
    """
    G = as_graph(G)
    n = len(G)
    A, degrees = G.get_properties("offdiag degrees-")
    degrees = degrees.to_dense(0)
    node_ids = np.arange(n) if nodes is None else np.unique(G.list_to_ids(nodes)).astype(np.int64)
    node_ids = node_ids[degrees[node_ids] > 1]
    degrees = degrees[node_ids]
    # A column for each node, with an entry for each of its neighbors
    neighbors = _offdiag_transpose(G)[:, node_ids].new()
    if G.is_directed():
        both_ways = binary.pair(neighbors & A[:, node_ids].new()).new()
    n_pairs = np.zeros(node_ids.size, np.int64)  # each pair is counted from both of its ends
    ends = np.unique(neighbors.to_coo(columns=False, values=False)[0]).astype(np.int64)
    for ids, rows, cols, common in _shared_neighbors(G, ends):
        other = ids[rows] != cols
        if G.is_directed():
            n_pairs += _count_pairs(ids, rows[other], cols[other], neighbors)
            # The one node that a pair shares may be v itself, if both of them point back to v
            one = other & (common == 1)
            n_pairs -= _count_pairs(ids, rows[one], cols[one], both_ways)
        else:
            # Two neighbors of v always share v
            two = other & (common > 1)
            n_pairs += _count_pairs(ids, rows[two], cols[two], neighbors)
    result = n_pairs / (degrees * (degrees - 1))
    return Vector.from_coo(node_ids, result, size=n, name="node_redundancy")
