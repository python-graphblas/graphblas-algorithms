from graphblas import Matrix, binary, monoid

from ..algorithms._helpers import as_undirected_graph, float_type
from .graphmatrix import adjacency_matrix
from .laplacianmatrix import row_sums

__all__ = ["directed_modularity_matrix", "modularity_matrix"]


def _modularity_matrix(A, k_out, k_in, name):
    """`A - k_out * k_in / k_out.sum()`."""
    dtype = float_type(A)
    if A.nvals == 0:
        return Matrix(dtype, A.nrows, A.ncols, name=name)
    total = k_out.reduce().get(0)
    if total == 0:  # then a node without edges matters too: its 0 / 0 is NaN
        k_out(~k_out.S) << 0
        k_in(~k_in.S) << 0
    X = k_out.outer(k_in, binary.times[dtype]).new(name=name)
    X /= total
    X << A - X
    return X


def modularity_matrix(G, nodes=None, *, weighted=True):
    """How many more edges join each two nodes than their degrees make likely.

    Entry `[i, j]` is `A[i, j] - k[i] * k[j] / k.sum()`, where `A` is the `adjacency_matrix` for the
    same arguments and `k` holds the sum of each of its rows: a node's sum of weights, or its degree
    if not `weighted`. The graph is an undirected one.

    The result is a float Matrix with an entry for every two nodes that have edges, about `n**2` in
    all, and a missing entry is 0. It is empty if there are no edges. If there are, but `k` adds up
    to 0, all is infinite or NaN.

    This is for small graphs, or for few `nodes`.
    """
    G = as_undirected_graph(G, directed="directed_modularity_matrix")
    A = adjacency_matrix(G, nodes, weighted=weighted)
    k = row_sums(A)
    return _modularity_matrix(A, k, k, "modularity_matrix")


def directed_modularity_matrix(G, nodes=None, *, weighted=True):
    """How many more edges go from each node to each other than their degrees make likely.

    Entry `[i, j]` is `A[i, j] - k_out[i] * k_in[j] / k_out.sum()`, where `A` is the
    `adjacency_matrix` for the same arguments, `k_out` holds the sum of each row and `k_in` of each
    column: a node's sums of weights, or its degrees if not `weighted`.

    The result is a float Matrix with an entry wherever `i` has outgoing edges and `j` incoming
    ones, and a missing entry is 0. Without edges, or if `k_out` adds up to 0, it is as for
    `modularity_matrix`.

    This is for small graphs, or for few `nodes`, as about `n**2` entries are there.
    """
    A = adjacency_matrix(G, nodes, weighted=weighted)
    k_out = row_sums(A)
    k_in = A.reduce_columnwise(monoid.plus[k_out.dtype]).new(name="k_in")
    return _modularity_matrix(A, k_out, k_in, "directed_modularity_matrix")
