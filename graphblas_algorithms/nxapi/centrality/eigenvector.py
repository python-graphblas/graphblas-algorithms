import numpy as np
from graphblas import Vector
from scipy.sparse.linalg import LinearOperator, eigs, eigsh

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._iteration import TotalChange, for_products
from graphblas_algorithms.algorithms._linear import multiply
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import networkx_errors
from ..exception import AmbiguousSolution, NetworkXPointlessConcept

__all__ = ["eigenvector_centrality", "eigenvector_centrality_numpy"]


@networkx_errors()
def eigenvector_centrality(G, max_iter=100, tol=1.0e-6, nstart=None, weight=None):
    G = to_graph(G, weight=weight, dtype=float)
    if len(G) == 0:
        raise NetworkXPointlessConcept("cannot compute centrality for the null graph")
    x = G.dict_to_vector(nstart, dtype=float, name="nstart")
    tol = TotalChange(len(G) * tol)  # NetworkX's `tol` is per node
    try:
        result = algorithms.eigenvector_centrality(
            G, weighted=True, max_iter=max_iter, tol=tol, nstart=x
        )
    except algorithms.exceptions.ConvergenceFailure as e:
        if e.change is None or not e.change < tol:
            raise
        result = e.result  # negative weights cancelled out, and NetworkX returns the zeros
    return G.vector_to_dict(result)


def eigenvector_centrality_numpy(G, weight=None, max_iter=50, tol=0):
    tol = float(tol)  # SciPy 1.18 crashes if it is no number
    G = to_graph(G, weight=weight, dtype=float)
    n = len(G)
    if n == 0:
        raise NetworkXPointlessConcept("cannot compute centrality for the null graph")
    directed = G.is_directed()
    is_connected = algorithms.is_strongly_connected if directed else algorithms.is_connected
    if not is_connected(G):
        raise AmbiguousSolution(
            "`eigenvector_centrality_numpy` does not give consistent results for "
            "disconnected graphs"
        )
    AT = for_products(G.get_property("AT"))
    if n < 3:  # which is too small for ARPACK
        values, vectors = np.linalg.eig(AT.to_dense(0, float))
        x = vectors[:, values.real.argmax()].real
    else:
        A = LinearOperator((n, n), lambda x: multiply(AT, x), dtype=float)
        find, which = (eigs, "LR") if directed else (eigsh, "LA")
        # The start should have no symmetry, as it could lack the vector we look for
        start = np.random.default_rng(0).random(n)
        x = find(A, k=1, which=which, v0=start, maxiter=max_iter, tol=tol)[1][:, 0].real
    x = x / np.copysign(np.linalg.norm(x), x.sum())
    return G.vector_to_dict(Vector.from_dense(x))
