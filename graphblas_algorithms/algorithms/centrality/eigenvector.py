from graphblas import Vector, binary

from .._helpers import as_graph, check_argument, check_real
from .._iteration import failure, for_products, is_answer, is_zero, length, normalize, step_change
from ..exceptions import GraphBlasAlgorithmException

__all__ = ["eigenvector_centrality"]


def eigenvector_centrality(G, *, weighted=True, max_iter=1000, tol=1e-6, nstart=None):
    """How central each node is, if edges from central nodes are what makes a node central.

    Each value is proportional to the sum of the values at the start of the node's incoming edges,
    times their weights. Of several components, usually all but one end up near 0. Weights may be
    negative, as correlations are. The sign of a value then says on which of two opposing sides the
    node is, and only its size how central it is.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        A Matrix is read as a directed graph, `G[i, j]` the weight of the edge i -> j.
    weighted : bool
        `weighted=False` leaves out the weights, so each edge counts as 1.
    max_iter : int
    tol : float or None
        Stop when the absolute changes of all nodes in a step add up to less than this share of the
        sum of the absolute values. None takes exactly `max_iter` steps.
        Where paths are long, as on a road network, the values may then still be far off, as each
        step changes little: give a smaller `tol` and more steps there.
    nstart : Vector, optional
        Where to start, a missing entry being 0. By default every node alike.

    Returns
    -------
    Vector
        A float for every node. Their squares add up to 1.

    Raises
    ------
    ConvergenceFailure
        If `max_iter` steps were not enough, as is usual for a directed graph without cycles. Its
        `result` has the values so far. Also if negative weights cancel out until every value is 0.

    Examples
    --------
    Bob and Eve have two friends each, but Bob's have more friends themselves:

    >>> import graphblas_algorithms as ga
    >>> one = ["ann", "ann", "bob", "cat", "dan", "eve"]
    >>> other = ["bob", "cat", "cat", "dan", "eve", "fay"]
    >>> friends = ga.Graph.from_edges(one, other)
    >>> centrality = friends.vector_to_dict(ga.eigenvector_centrality(friends))
    >>> {name: round(value, 2) for name, value in centrality.items()}
    {'ann': 0.48, 'bob': 0.48, 'cat': 0.6, 'dan': 0.36, 'eve': 0.2, 'fay': 0.09}
    """
    G = as_graph(G, weighted=weighted)
    check_real(G._A, "The edge weights")
    N = len(G)
    x = Vector(float, N, name="eigenvector_centrality")
    if N == 0:
        return x
    if nstart is None:
        x << 1.0 / N
    else:
        x[:] = 0.0
        check_argument(G, nstart, "nstart")
        x(binary.plus) << nstart
        denom = x.reduce().get(0)
        if denom == 0:
            raise GraphBlasAlgorithmException(
                "initial vector cannot have all zero values, or values that sum to 0"
            )
        x *= 1.0 / denom  # so that values that are all negative become positive

    # Power iteration
    # `AT @ xprev` is many times faster than `xprev @ A`; see `pagerank`
    AT = for_products(G.get_property("AT"))
    xprev = Vector(float, N, name="x_prev")
    # A share of the values stays where it is, or they would never settle in a bipartite graph.
    # The product's length nears the greatest eigenvalue, and a share of that size cancels the
    # opposite one, however small the weights. If those are negative, the opposite one may be the
    # answer, so the share is twice that.
    times = 2.0 if G.get_property("has_negative_edges+") else 1.0
    y = Vector(float, N, name="y")
    normalize(x, "L2")
    stay = 0.0
    change = None
    for _ in range(max_iter):
        xprev << x
        y << AT @ xprev
        if stay < 1.0:
            stay = max(stay, min(1.0, times * length(y)))
            x *= stay or 1.0
        x += y
        normalize(x, "L2")
        if tol is not None:
            change = step_change(xprev, x, tol)
            if not change >= tol:  # or it is NaN
                break
    if is_answer(x, change, tol) and not is_zero(x):
        return x
    raise failure(G, max_iter, change, x)
