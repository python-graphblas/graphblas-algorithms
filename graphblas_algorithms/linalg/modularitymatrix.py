from graphblas import Matrix, binary, monoid

from ..algorithms._helpers import as_graph, as_undirected_graph
from .laplacianmatrix import _laplacian_helper

__all__ = ["directed_modularity_matrix", "modularity_matrix"]


def _modularity_matrix(A, k_out, k_in, name):
    """`A - k_out * k_in / m`; all NaN where the weights sum to zero, as NetworkX's 0 / 0 is."""
    m = k_out.reduce().get(0)
    if not m:
        X = Matrix(float, A.nrows, A.ncols, name=name)
        X << float("nan")
        return X
    X = k_out.outer(k_in, binary.times[float]).new(name=name)
    X /= m
    X << A - X
    return X


def modularity_matrix(G, nodelist=None, is_weighted=False, *, name="modularity_matrix"):
    """How many more edges join each two nodes than their degrees make likely.

    Entry `[i, j]` is `A[i, j] - k[i] * k[j] / k.sum()`, where `k` holds the sum of each row of `A`:
    a node's degree, or with `is_weighted` its sum of weights. The graph is an undirected one. The
    result is a float Matrix with an entry for every two nodes that have edges, about `n**2` in all;
    a missing entry is 0. All are NaN if `k` adds up to 0. `nodelist` is as for `laplacian_matrix`.
    """
    G = as_undirected_graph(G, directed="directed_modularity_matrix")
    k, A = _laplacian_helper(G, nodelist, is_weighted, dtype=float)
    return _modularity_matrix(A, k, k, name)


def directed_modularity_matrix(
    G, nodelist=None, is_weighted=False, *, name="directed_modularity_matrix"
):
    """How many more edges go from each node to each other than their degrees make likely.

    Entry `[i, j]` is `A[i, j] - k_out[i] * k_in[j] / k_out.sum()`, where `k_out` holds the sum of
    each row of `A` and `k_in` of each column: a node's degrees, or with `is_weighted` its sums of
    weights. The result is a float Matrix with an entry wherever `i` has outgoing edges and `j`
    incoming ones; a missing entry is 0. All are NaN if `k_out` adds up to 0. `nodelist` is as for
    `laplacian_matrix`.
    """
    G = as_graph(G)
    k_out, A = _laplacian_helper(G, nodelist, is_weighted, dtype=float)
    k_in = A.reduce_columnwise(monoid.plus[float]).new(name="k_in")
    return _modularity_matrix(A, k_out, k_in, name)
