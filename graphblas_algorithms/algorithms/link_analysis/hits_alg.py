from graphblas import Vector

from .._helpers import is_converged, normalize
from ..exceptions import ConvergenceFailure

__all__ = ["hits"]


def hits(G, max_iter=100, tol=1.0e-8, nstart=None, normalized=True):
    N = len(G)
    h = Vector(float, N, name="h")
    a = Vector(float, N, name="a")
    if N == 0:
        return h, a
    if nstart is None:
        h << 1.0 / N
    else:
        h << nstart
        denom = h.reduce().get(0)
        h *= 1.0 / denom

    # `AT @ h` is many times faster than `h @ A`; see `pagerank`
    A, AT = G.get_properties("A AT")

    # Power iteration: make up to max_iter iterations
    hprev = Vector(float, N, name="h_prev")
    for _i in range(max_iter):
        hprev, h = h, hprev
        a << AT @ hprev
        h << A @ a
        normalize(h, "Linf")
        if is_converged(hprev, h, tol / N):  # sum(abs(hprev - h)) < tol
            break
    else:
        raise ConvergenceFailure(max_iter)
    how = "L1" if normalized else "Linf"
    normalize(h, how)
    normalize(a, how)
    h.name = "hits_h"
    a.name = "hits_a"
    return h, a
