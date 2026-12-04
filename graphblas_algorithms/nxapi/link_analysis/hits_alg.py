from graphblas import io as gb_io

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ..exception import NetworkXError, PowerIterationFailedConvergence

__all__ = ["hits"]


def _by_node(G, values):
    """`values`, indexed by id, as a dict of Python floats in `G`'s node order."""
    return dict(zip(G._key_to_id, values[list(G._key_to_id.values())].tolist(), strict=True))


def _hits_svd(G, max_iter, tol, nstart, normalized):
    """NetworkX's `method="svd"`, the largest singular vectors of the matrix by SciPy's `svds`.

    The calls are NetworkX's, on this backend's matrix: `nstart` is the start vector in the
    order its values come, `max_iter` and `tol` go to ARPACK, and the vectors' sign, which
    ARPACK picks, stays unless `normalized` divides it out.
    """
    import numpy as np
    import scipy as sp

    A = gb_io.to_scipy_sparse(G._A, format="csr")
    if nstart is not None:
        nstart = np.array(list(nstart.values()))
    if max_iter <= 0:
        raise PowerIterationFailedConvergence(max_iter)
    try:
        _, _, vt = sp.sparse.linalg.svds(A, k=1, v0=nstart, maxiter=max_iter, tol=tol)
    except sp.sparse.linalg.ArpackNoConvergence as exc:
        raise PowerIterationFailedConvergence(max_iter) from exc
    a = vt.flatten().real
    h = A @ a
    if normalized:
        h /= h.sum()
        a /= a.sum()
    return _by_node(G, h), _by_node(G, a)


def hits(G, max_iter=100, tol=1.0e-8, nstart=None, normalized=True, *, method="power_iteration"):
    if method not in ("power_iteration", "svd"):
        raise ValueError(f"method not supported: {method}")
    G = to_graph(G, weight="weight", dtype=float)
    if len(G) == 0:
        return {}, {}
    if method == "svd":
        return _hits_svd(G, max_iter, tol, nstart, normalized)
    x = None
    if nstart is not None:
        if missing := G._key_to_id.keys() - nstart.keys():
            raise NetworkXError(f"nstart must have a value for every node; missing: {missing}")
        x = G.dict_to_vector(nstart, dtype=float, name="nstart")
        if x.reduce().get(0) == 0:
            raise NetworkXError("nstart values must not sum to zero")
    try:
        h, a = algorithms.hits(G, max_iter=max_iter, tol=tol, nstart=x, normalized=normalized)
    except algorithms.exceptions.ConvergenceFailure as e:
        raise PowerIterationFailedConvergence(*e.args) from e
    return G.vector_to_nodemap(h, fill_value=0.0), G.vector_to_nodemap(a, fill_value=0.0)
