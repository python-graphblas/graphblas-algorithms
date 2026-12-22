from graphblas import io as gb_io

from graphblas_algorithms.algorithms._helpers import as_graph

from .bethehessianmatrix import bethe_hessian_matrix
from .graphmatrix import adjacency_matrix
from .laplacianmatrix import laplacian_matrix, normalized_laplacian_matrix
from .modularitymatrix import directed_modularity_matrix, modularity_matrix

__all__ = [
    "adjacency_spectrum",
    "bethe_hessian_spectrum",
    "laplacian_spectrum",
    "modularity_spectrum",
    "normalized_laplacian_spectrum",
]


def adjacency_spectrum(G, is_weighted=False):
    """The eigenvalues of `adjacency_matrix`, a NumPy array of complex numbers in no set order.

    The matrix is made dense and the solver takes cubic time, so this suits graphs of a few
    thousand nodes at most.
    """
    from scipy.linalg import eigvals

    G = as_graph(G)
    return eigvals(gb_io.to_scipy_sparse(adjacency_matrix(G, is_weighted=is_weighted)).toarray())


def laplacian_spectrum(G, is_weighted=False):
    """The eigenvalues of `laplacian_matrix` in rising order, a NumPy array.

    As in NetworkX, only the lower triangle of the dense matrix is read, in row order, so for a
    directed graph these are not the eigenvalues of its Laplacian.

    The matrix is made dense and the solver takes cubic time, so this suits graphs of a few
    thousand nodes at most.
    """
    from scipy.linalg import eigvalsh

    G = as_graph(G)
    return eigvalsh(gb_io.to_scipy_sparse(laplacian_matrix(G, is_weighted=is_weighted)).toarray())


def normalized_laplacian_spectrum(G, is_weighted=False):
    """The eigenvalues of `normalized_laplacian_matrix` in rising order, a NumPy array.

    Only the lower triangle is read, as in `laplacian_spectrum`.
    The matrix is made dense and the solver takes cubic time, so this suits graphs of a few
    thousand nodes at most.
    """
    from scipy.linalg import eigvalsh

    G = as_graph(G)
    A = normalized_laplacian_matrix(G, is_weighted=is_weighted)
    return eigvalsh(gb_io.to_scipy_sparse(A).toarray())


def modularity_spectrum(G, is_weighted=False):
    """The eigenvalues of the modularity matrix, a NumPy array of complex numbers in no set order.

    A directed graph takes `directed_modularity_matrix`. SciPy raises ValueError where the matrix
    is NaN, which is where there are no edges.
    The matrix is made dense and the solver takes cubic time, so this suits graphs of a few
    thousand nodes at most.
    """
    from scipy.linalg import eigvals

    G = as_graph(G)
    matrix = directed_modularity_matrix if G.is_directed() else modularity_matrix
    return eigvals(matrix(G, is_weighted=is_weighted).to_dense(fill_value=0))


def bethe_hessian_spectrum(G, r=None):
    """The eigenvalues of `bethe_hessian_matrix` in rising order, a NumPy array.

    The matrix is made dense and the solver takes cubic time, so this suits graphs of a few
    thousand nodes at most.
    """
    from scipy.linalg import eigvalsh

    G = as_graph(G)
    return eigvalsh(gb_io.to_scipy_sparse(bethe_hessian_matrix(G, r=r)).toarray())
