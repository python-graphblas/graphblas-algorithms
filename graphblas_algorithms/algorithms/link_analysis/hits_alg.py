from typing import NamedTuple

from graphblas import Vector

from .._helpers import as_graph, check_argument, check_real
from .._iteration import failure, for_products, is_answer, is_zero, normalize, step_change
from ..exceptions import GraphBlasAlgorithmException

__all__ = ["hits"]


class Hits(NamedTuple):
    """What `hits` returns."""

    hubs: Vector
    authorities: Vector


def hits(G, *, weighted=True, max_iter=1000, tol=1e-6, nstart=None, normalized=True):
    """How good each node is as a hub, with edges to good authorities, and as an authority.

    A node's hub score is proportional to the sum of the authority scores that its edges lead to,
    times their weights, and its authority score to the sum of the hub scores that its edges come
    from. In an undirected graph the two are the same. A negative weight counts against a node.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        A Matrix is read as a directed graph, `G[i, j]` the weight of the edge i -> j.
    weighted : bool
        `weighted=False` leaves out the weights, so each edge counts as 1.
    max_iter : int
    tol : float or None
        Stop when the absolute changes of all hub scores in a step add up to less than this share
        of the sum of their absolute values. None takes exactly `max_iter` steps.
        Where paths are long, as on a road network, the scores may then still be far off, as each
        step changes little: give a smaller `tol` and more steps there.
    nstart : Vector, optional
        The hub scores to start from. By default every node alike.
    normalized : bool
        Whether the scores of each kind add up to 1, or the greatest of them is 1.

    Returns
    -------
    hubs, authorities : Vector
        Floats, in which a missing entry is 0. Both are empty if the graph has no edges.

    Raises
    ------
    ConvergenceFailure
        If `max_iter` steps were not enough. Its `result` has the scores so far. Also if negative
        weights cancel out until every score is 0.
    """
    G = as_graph(G, weighted=weighted)
    check_real(G._A, "The edge weights")
    N = len(G)
    h = Vector(float, N, name="hubs")
    a = Vector(float, N, name="authorities")
    if N == 0:
        return Hits(h, a)
    if nstart is None:
        h << 1.0 / N
    else:
        check_argument(G, nstart, "nstart")
        h << nstart
        denom = h.reduce().get(0)
        if denom == 0:
            raise GraphBlasAlgorithmException("nstart must not sum to 0")
        h *= 1.0 / denom

    # `AT @ h` is many times faster than `h @ A`; see `pagerank`
    AT = for_products(G.get_property("AT"))
    A = for_products(G.get_property("A")) if G.is_directed() else AT

    # Power iteration
    hprev = Vector(float, N, name="hubs")
    change = None
    for _ in range(max_iter):
        hprev, h = h, hprev
        a << AT @ hprev
        h << A @ a
        normalize(h, "Linf")
        if tol is not None:
            change = step_change(hprev, h, tol)
            if not change >= tol:  # or it is NaN
                break
    how = "L1" if normalized else "Linf"
    result = Hits(normalize(h, how), normalize(a, how))
    cancelled = h.nvals > 0 and is_zero(h)  # without edges there are no entries
    if is_answer(h, change, tol) and not cancelled:
        return result
    raise failure(G, max_iter, change, result)
