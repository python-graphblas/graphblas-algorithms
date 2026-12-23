import numpy as np
import scipy as sp

from ..algorithms._helpers import float_type, no_negative_weights
from .bethehessianmatrix import bethe_hessian_matrix
from .graphmatrix import adjacency_matrix
from .laplacianmatrix import _laplacian, normalized_laplacian_matrix, row_sums
from .modularitymatrix import modularity_matrix

__all__ = [
    "adjacency_spectrum",
    "bethe_hessian_spectrum",
    "laplacian_spectrum",
    "modularity_spectrum",
    "normalized_laplacian_spectrum",
]


def _eigenvalues(solve, A):
    if A.nrows == 0:  # SciPy 1.13 fails on it
        return np.empty(0, float if solve is sp.linalg.eigvalsh else complex)
    return solve(A.to_dense(0, float_type(A)))  # SciPy solves for FP32 or INT8 in FP32


def adjacency_spectrum(G, *, weighted=True):
    """The eigenvalues of `adjacency_matrix`, a NumPy array of complex numbers in no set order.

    The matrix is made dense and the solver takes cubic time, so this is for small graphs, of a few
    thousand nodes at most.
    """
    return _eigenvalues(sp.linalg.eigvals, adjacency_matrix(G, weighted=weighted))


def laplacian_spectrum(G, *, weighted=True):
    """The eigenvalues of `laplacian_matrix` in rising order, a NumPy array.

    As in NetworkX, only the lower triangle of the dense matrix is read, in row order, so for a
    directed graph these are not the eigenvalues of its Laplacian. Like `adjacency_spectrum`, it is
    for small graphs.
    """
    A = adjacency_matrix(G, weighted=weighted)
    return _eigenvalues(sp.linalg.eigvalsh, _laplacian(row_sums(A), A, "laplacian"))


@no_negative_weights
def normalized_laplacian_spectrum(G, *, weighted=True):
    """The eigenvalues of `normalized_laplacian_matrix` in rising order, a NumPy array.

    Only the lower triangle is read, as in `laplacian_spectrum`. Like `adjacency_spectrum`, it is
    for small graphs.
    """
    return _eigenvalues(
        sp.linalg.eigvalsh, normalized_laplacian_matrix.unchecked(G, weighted=weighted)
    )


@no_negative_weights
def modularity_spectrum(G, *, weighted=True):
    """The eigenvalues of `modularity_matrix`, a NumPy array of complex numbers in no set order.

    SciPy raises ValueError where the matrix is not finite. Like `adjacency_spectrum`, it is for
    small graphs.
    """
    return _eigenvalues(sp.linalg.eigvals, modularity_matrix.unchecked(G, weighted=weighted))


@no_negative_weights
def bethe_hessian_spectrum(G, *, r=None, weighted=True):
    """The eigenvalues of `bethe_hessian_matrix` in rising order, a NumPy array.

    Like `adjacency_spectrum`, it is for small graphs.
    """
    return _eigenvalues(
        sp.linalg.eigvalsh, bethe_hessian_matrix.unchecked(G, r=r, weighted=weighted)
    )
