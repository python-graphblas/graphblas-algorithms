from graphblas import io as gb_io

from .graphmatrix import adjacency_matrix

__all__ = ["adjacency_spectrum"]


def adjacency_spectrum(G, is_weighted=False):
    """The eigenvalues of `adjacency_matrix`, a NumPy array of complex numbers in no set order.

    The matrix is made dense, so this takes memory for the square of the number of nodes.
    """
    from scipy.linalg import eigvals

    return eigvals(gb_io.to_scipy_sparse(adjacency_matrix(G, is_weighted=is_weighted)).toarray())
