from graphblas import Matrix, binary, monoid

from ..algorithms._chunks import check_dense
from ..algorithms._helpers import as_graph, no_negative_weights
from .graphmatrix import adjacency_matrix
from .laplacianmatrix import row_sums

__all__ = ["directed_modularity_matrix", "modularity_matrix"]


@no_negative_weights
def modularity_matrix(G, nodes=None, *, weighted=True):
    """How many more edges go from each node to each other than their degrees make likely.

    Entry `[i, j]` is `A[i, j] - k_out[i] * k_in[j] / k_out.sum()`, where `A` is the
    `adjacency_matrix` for the same arguments, `k_out` holds the sum of each row and `k_in` of each
    column: a node's sums of weights, or its degrees if not `weighted`. In an undirected graph the
    two are the same.

    The result is a float Matrix with an entry wherever `i` has outgoing edges and `j` incoming
    ones, in an undirected graph for every two nodes that have edges: up to `n**2` in all. A missing
    entry is 0. It is empty if there are no edges. If there are, but `k_out` adds up to 0, all is
    infinite or NaN. ValueError is raised if a weight is negative.

    This is for small graphs, or for few `nodes`.
    """
    G = as_graph(G)
    A = adjacency_matrix(G, nodes, weighted=weighted)
    k_out = k_in = row_sums(A)
    if G.is_directed():
        k_in = A.reduce_columnwise(monoid.plus[k_out.dtype]).new(name="k_in")
    if A.nvals == 0:
        return Matrix(k_out.dtype, A.nrows, A.ncols, name="modularity_matrix")
    total = k_out.reduce().get(0)
    if total == 0:  # then a node without edges matters too: its 0 / 0 is NaN
        k_out(~k_out.S) << 0
        k_in(~k_in.S) << 0
    check_dense(k_out.nvals, k_in.nvals, 2 * k_out.dtype.np_type.itemsize)  # and for `A - X`
    X = k_out.outer(k_in, binary.times[k_out.dtype]).new(name="modularity_matrix")
    X /= total
    X << A - X
    return X


@no_negative_weights
def directed_modularity_matrix(G, nodes=None, *, weighted=True):
    """What `modularity_matrix` gives, which takes directed graphs too."""
    return modularity_matrix.unchecked(G, nodes, weighted=weighted)
