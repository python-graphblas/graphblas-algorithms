from graphblas import unary

__all__ = ["adjacency_matrix"]


def adjacency_matrix(G, nodelist=None, dtype=None, is_weighted=False, *, name="adjacency_matrix"):
    """The matrix with 1 in row `i` and column `j` for each edge from node `i` to node `j`.

    With `is_weighted` it holds the edges' weights instead. Either way a missing entry means no
    edge, and the values have the weights' type unless `dtype` is given. `nodelist`, a list of
    labels, says which nodes to take and in what order; by default it is all, in row order.
    """
    if dtype is None:
        dtype = G._A.dtype
    if nodelist is None:
        if not is_weighted:
            return unary.one[dtype](G._A).new(name=name)
        return G._A.dup(dtype, name=name)
    ids = G.list_to_ids(nodelist)
    A = G._A[ids, ids].new(dtype, name=name)
    if not is_weighted:
        A << unary.one(A)
    return A
