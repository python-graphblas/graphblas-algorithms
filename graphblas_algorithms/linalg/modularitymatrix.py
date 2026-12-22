from graphblas import Matrix, binary, monoid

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
    k, A = _laplacian_helper(G, nodelist, is_weighted)
    return _modularity_matrix(A, k, k, name)


def directed_modularity_matrix(
    G, nodelist=None, is_weighted=False, *, name="directed_modularity_matrix"
):
    k_out, A = _laplacian_helper(G, nodelist, is_weighted)
    k_in = A.reduce_columnwise(monoid.plus[k_out.dtype]).new(name="k_in")
    return _modularity_matrix(A, k_out, k_in, name)
