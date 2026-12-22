from graphblas import dtypes, unary

from ..algorithms._helpers import as_graph
from ..classes._utils import check_fits

__all__ = ["adjacency_matrix"]


def adjacency_matrix(G, nodelist=None, dtype=None, is_weighted=False, *, name="adjacency_matrix"):
    """The matrix with 1 in row `i` and column `j` for each edge from node `i` to node `j`.

    With `is_weighted` it holds the edges' weights instead. Either way a missing entry means no
    edge, and the values have the weights' type unless `dtype` is given. It is an error if an
    integer `dtype` cannot hold one. `nodelist`, a list of labels, says which nodes to take and in
    what order; by default it is all, in row order.
    """
    G = as_graph(G, values=is_weighted)
    dtype = G._A.dtype if dtype is None else dtypes.lookup_dtype(dtype)
    A = G._A
    if nodelist is not None:
        ids = G.list_to_ids(nodelist)
        A = A[ids, ids].new()
    if not is_weighted:
        return unary.one[dtype](A).new(name=name)
    if dtype != A.dtype:
        check_fits(A.to_coo(rows=False, columns=False)[2], dtype.np_type)
    return A.dup(dtype, name=name)
