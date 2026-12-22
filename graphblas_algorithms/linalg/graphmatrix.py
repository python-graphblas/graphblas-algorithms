from graphblas import dtypes, unary

from ..algorithms._helpers import as_graph
from ..classes._utils import check_fits

__all__ = ["adjacency_matrix"]


def adjacency_matrix(G, nodes=None, *, weighted=True, dtype=None):
    """The matrix with the weight of the edge from node `i` to node `j` in row `i` and column `j`.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
    nodes : list, optional
        The labels of the nodes to take, in the order of the rows. Edges to other nodes are left
        out. By default it is all nodes, in row order.
    weighted : bool
        Whether to hold the weights, or 1 for every edge. A graph without weights has only 1.
    dtype : optional
        The type of the values. By default it is that of the weights, or INT64 without weights. It
        is an error if an integer type cannot hold a weight.

    Returns
    -------
    Matrix
        A missing entry means that there is no edge.
    """
    G = as_graph(G, values=False)
    A = G._A
    if nodes is not None:
        ids = G.list_to_ids(nodes)
        A = A[ids, ids].new()
    if not weighted or G._weight is None:
        dtype = dtypes.INT64 if dtype is None else dtypes.lookup_dtype(dtype)
        return unary.one[dtype](A).new(name="adjacency_matrix")
    dtype = A.dtype if dtype is None else dtypes.lookup_dtype(dtype)
    if dtype != A.dtype:
        check_fits(A.to_coo(rows=False, columns=False)[2], dtype.np_type)
    return A.dup(dtype, name="adjacency_matrix")
