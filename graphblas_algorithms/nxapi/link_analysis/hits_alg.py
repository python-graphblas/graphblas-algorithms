import inspect

import networkx as nx
from graphblas import Vector
from graphblas.io import to_scipy_sparse

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._iteration import TotalChange, normalize
from graphblas_algorithms.algorithms.exceptions import ConvergenceFailure
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import networkx_errors
from ..exception import NetworkXError, PowerIterationFailedConvergence

__all__ = ["hits"]

# Before 3.7, NetworkX's `hits` has no `method`, and always computes singular vectors
_ALWAYS_SVD = "method" not in inspect.signature(nx.hits).parameters


@networkx_errors()
def hits(G, max_iter=100, tol=1.0e-8, nstart=None, normalized=True, *, method="power_iteration"):
    if method not in {"power_iteration", "svd"}:
        raise ValueError(f"method not supported: {method}")
    G = to_graph(G, weight="weight", dtype=float)
    if len(G) == 0:
        return {}, {}
    x = None
    if nstart is not None:
        if missing := G._key_to_id.keys() - nstart.keys():
            raise NetworkXError(f"nstart must have a value for every node; missing: {missing}")
        x = G.dict_to_vector(nstart, dtype=float, name="nstart")
    if method == "svd":
        return _hits_svd(G, max_iter, tol, x, normalized)
    if x is not None and x.reduce().get(0) == 0:
        raise NetworkXError("nstart values must not sum to zero")
    try:
        h, a = algorithms.hits(
            G,
            weighted=True,
            max_iter=max_iter,
            tol=TotalChange(tol),
            nstart=x,
            normalized=normalized,
        )
    except ConvergenceFailure:
        if _ALWAYS_SVD:
            return _hits_svd(G, max_iter, tol, x, normalized)
        raise
    if _ALWAYS_SVD and not normalized:  # then `a` has length 1, not a greatest value of 1
        h << G._A @ normalize(a, "L2")
    return G.vector_to_dict(h, fill_value=0.0), G.vector_to_dict(a, fill_value=0.0)


def _hits_svd(G, max_iter, tol, nstart, normalized):
    """NetworkX's `method="svd"`: the matrix's largest singular vectors, by ARPACK."""
    from scipy.sparse.linalg import ArpackNoConvergence, svds

    if max_iter <= 0:
        raise PowerIterationFailedConvergence(max_iter)
    A = to_scipy_sparse(G._A).astype(float)  # SciPy 1.13 refuses integers
    v0 = None if nstart is None else nstart.to_dense()
    try:
        _, _, vt = svds(A, k=1, v0=v0, maxiter=max_iter, tol=tol)
    except ArpackNoConvergence as e:
        raise PowerIterationFailedConvergence(max_iter) from e
    a = vt.flatten()
    h = A @ a
    if normalized:
        h /= h.sum()
        a /= a.sum()
    return tuple(G.vector_to_dict(Vector.from_dense(v)) for v in (h, a))
