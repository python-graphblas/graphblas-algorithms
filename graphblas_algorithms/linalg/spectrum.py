import numpy as np
import scipy as sp

from ..algorithms._helpers import float_type, no_negative_weights, to_array
from .bethehessianmatrix import bethe_hessian_matrix
from .graphmatrix import adjacency_matrix
from .laplacianmatrix import (
    _laplacian,
    magnetic_laplacian_matrix,
    normalized_laplacian_matrix,
    row_sums,
)
from .modularitymatrix import modularity_matrix

__all__ = [
    "adjacency_spectrum",
    "bethe_hessian_spectrum",
    "laplacian_spectrum",
    "magnetic_spectrum",
    "modularity_spectrum",
    "normalized_laplacian_spectrum",
]


def _dense(A):
    return to_array(A, dtype=float_type(A).np_type)  # SciPy solves for FP32 or INT8 in FP32


def _eigenvalues(A):
    """Of an array that is taken to be symmetric, or Hermitian: only its lower triangle is read."""
    return sp.linalg.eigvalsh(A) if len(A) else np.empty(0)  # SciPy 1.13 fails without rows


def _eigenvalues_of_any(A):
    """As complex numbers. For a symmetric array it takes a fraction of the time."""
    if len(A) == 0 or sp.linalg.ishermitian(A):  # to the last bit
        return _eigenvalues(A).astype(complex)
    return sp.linalg.eigvals(A)


def adjacency_spectrum(G, *, weighted=True):
    """The eigenvalues of `adjacency_matrix`, a NumPy array of complex numbers in no set order.

    The matrix is made dense and the solver takes cubic time, so this is for small graphs, of a few
    thousand nodes at most.
    """
    return _eigenvalues_of_any(_dense(adjacency_matrix(G, weighted=weighted)))


def laplacian_spectrum(G, *, weighted=True):
    """The eigenvalues of `laplacian_matrix` in rising order, a NumPy array.

    As in NetworkX, only the lower triangle of the dense matrix is read, in row order, so for a
    directed graph these are not the eigenvalues of its Laplacian. Like `adjacency_spectrum`, it is
    for small graphs.
    """
    A = adjacency_matrix(G, weighted=weighted)
    return _eigenvalues(_dense(_laplacian(row_sums(A), A, "laplacian")))


def magnetic_spectrum(G, *, q=0.25, normalized=False, weighted=True):
    """The eigenvalues of `magnetic_laplacian_matrix` in rising order, a NumPy array of floats.

    `G` is directed, and `q` and `normalized` are those of the matrix, which says what they do.
    Weights may be negative. With complex weights the matrix is not Hermitian and only its lower
    triangle is read, as in NetworkX. Like `adjacency_spectrum`, it is for small graphs.
    """
    L = magnetic_laplacian_matrix(G, q=q, normalized=normalized, weighted=weighted)
    return _eigenvalues(_dense(L))


@no_negative_weights
def normalized_laplacian_spectrum(G, *, weighted=True):
    """The eigenvalues of `normalized_laplacian_matrix` in rising order, a NumPy array.

    Only the lower triangle is read, as in `laplacian_spectrum`. Like `adjacency_spectrum`, it is
    for small graphs.
    """
    return _eigenvalues(_dense(normalized_laplacian_matrix.unchecked(G, weighted=weighted)))


@no_negative_weights
def modularity_spectrum(G, *, weighted=True):
    """The eigenvalues of `modularity_matrix`, a NumPy array of complex numbers in no set order.

    SciPy raises ValueError where the matrix is not finite. Like `adjacency_spectrum`, it is for
    small graphs.
    """
    return _eigenvalues_of_any(_dense(modularity_matrix.unchecked(G, weighted=weighted)))


@no_negative_weights
def bethe_hessian_spectrum(G, *, r=None, weighted=True):
    """The eigenvalues of `bethe_hessian_matrix` in rising order, a NumPy array.

    Like `adjacency_spectrum`, it is for small graphs.
    """
    return _eigenvalues(_dense(bethe_hessian_matrix.unchecked(G, r=r, weighted=weighted)))
