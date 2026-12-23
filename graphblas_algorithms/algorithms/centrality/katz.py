from graphblas import Scalar, Vector, binary
from graphblas.core.utils import output_type
from graphblas.semiring import plus_second, plus_times

from .._helpers import as_graph, check_argument, check_real
from .._iteration import failure, for_products, is_answer, length, normalize, step_change
from ..exceptions import GraphBlasAlgorithmException

__all__ = ["katz_centrality"]


def katz_centrality(
    G,
    alpha=0.1,
    beta=1.0,
    *,
    weighted=True,
    max_iter=1000,
    tol=1e-6,
    nstart=None,
    normalized=True,
):
    """How many walks end at each node, each further edge making a walk count for less.

    The values solve `x = alpha * A.T @ x + beta`: a walk of `k` edges counts `alpha**k` times the
    product of its weights and the `beta` of the node it starts from. So with negative weights, a
    walk can count against a node.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        A Matrix is read as a directed graph, `G[i, j]` the weight of the edge i -> j.
    alpha : float
        What each further edge multiplies a walk by. There is an answer only if it is below 1 over
        the greatest eigenvalue of the graph's matrix.
    beta : float or Vector
        What a walk without edges counts. A Vector has a value for every node.
    weighted : bool
        `weighted=False` leaves out the weights, so each edge counts as 1.
    max_iter : int
    tol : float or None
        Stop when the absolute changes of all nodes in a step add up to less than this share of the
        sum of the absolute values. None takes exactly `max_iter` steps.
    nstart : Vector, optional
        Where to start. By default 0.
    normalized : bool
        Whether to scale the values so that their squares add up to 1.

    Returns
    -------
    Vector
        A float for every node.

    Raises
    ------
    ConvergenceFailure
        If `max_iter` steps were not enough. Its `result` has the values so far. If `alpha` is too
        large there is no answer, and the message says about how small it must be. With a loose
        `tol`, or None, the steps can end before that shows, at values that mean nothing.
    """
    G = as_graph(G, weighted=weighted)
    check_real(G._A, "The edge weights")
    N = len(G)
    x = Vector(float, N, name="katz_centrality")
    if N == 0:
        return x
    if nstart is None:
        x << 0.0
    else:
        check_argument(G, nstart, "nstart")
        x << nstart
    if output_type(beta) is not Vector:
        b = Scalar.from_value(beta, dtype=float, name="beta")
    else:
        b = beta
        if b.nvals != N:
            raise GraphBlasAlgorithmException("beta must have a value for every node")

    if (iso_value := G.get_property("iso_value")) is not None:
        # Fold the iso-value into alpha
        unit = iso_value.get()
        semiring = plus_second[float]
    else:
        unit = 1.0
        semiring = plus_times[float]

    # `AT @ xprev` is many times faster than `xprev @ A`; see `pagerank`
    AT = G.get_property("AT")
    if iso_value is None:
        AT = for_products(AT)

    # Power iteration
    xprev = Vector(float, N, name="katz_centrality")
    change = None
    for _ in range(max_iter):
        xprev, x = x, xprev
        # x << alpha * semiring(AT @ xprev) + beta
        x << semiring(AT @ xprev)
        x *= alpha * unit
        # Accumulate into every node: `x += b` with a Scalar reaches only the product's entries.
        x(binary.plus) << b
        if tol is not None:
            change = step_change(xprev, x, tol)
            if not change >= tol:  # or it is NaN
                break
    if normalized:
        normalize(x, "L2")
    if is_answer(x, change, tol):
        return x
    # Without `beta`, each step ends up multiplying the values by this
    xprev << 1.0
    for _ in range(20):
        xprev << semiring(AT @ normalize(xprev, "L2"))
    growth = abs(unit) * length(xprev)
    hint = None
    if abs(alpha) * growth >= 1:
        hint = (
            "alpha may be too large: it must be below 1 over the greatest eigenvalue of the "
            f"graph's matrix, by a quick estimate {1 / growth:.3g}"
        )
    raise failure(G, max_iter, change, x, hint)
