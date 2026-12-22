from graphblas import Vector

from .._helpers import is_converged, normalize
from ..exceptions import ConvergenceFailure, GraphBlasAlgorithmException, PointlessConcept

__all__ = ["eigenvector_centrality"]


def eigenvector_centrality(G, max_iter=100, tol=1.0e-6, nstart=None, name="eigenvector_centrality"):
    N = len(G)
    if N == 0:
        raise PointlessConcept("cannot compute centrality for the null graph")
    x = Vector(float, N, name="x")
    if nstart is None:
        x << 1.0 / N
    else:
        x << nstart
        denom = x.reduce().get(0)  # why not use L2 norm?
        if denom == 0:
            raise GraphBlasAlgorithmException("initial vector cannot have all zero values")
        x *= 1.0 / denom

    # Power iteration: make up to max_iter iterations
    # `AT @ xprev` is many times faster than `xprev @ A`; see `pagerank`
    AT = G.get_property("AT")
    xprev = Vector(float, N, name="x_prev")
    for _i in range(max_iter):
        xprev << x
        x += AT @ xprev
        normalize(x, "L2")
        if is_converged(xprev, x, tol):  # sum(abs(xprev - x)) < N * tol
            x.name = name
            return x
    raise ConvergenceFailure(max_iter)
