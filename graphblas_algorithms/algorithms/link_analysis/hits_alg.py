from graphblas import Vector

from .._helpers import as_graph, is_converged, normalize
from ..exceptions import ConvergenceFailure

__all__ = ["hits"]


def hits(G, max_iter=100, tol=1.0e-8, nstart=None, normalized=True):
    """How good each node is as a hub, with edges to good authorities, and as an authority.

    Returns `(hubs, authorities)`, two float Vectors in which a missing entry is 0. A node's hub
    score is proportional to the sum of the authority scores that its edges lead to, times their
    weights, and its authority score to the sum of the hub scores that its edges come from. Each
    Vector adds up to 1, or has a greatest value of 1 if `normalized` is False. Both are empty if
    the graph has no edges.

    The search starts from `nstart`, a Vector of hub scores, or from equal ones. Each step scales
    the greatest hub score to 1. The search stops when a step changes the hub scores by less than
    `tol` in total, and raises ConvergenceFailure if `max_iter` steps do not get there.
    """
    G = as_graph(G)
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
