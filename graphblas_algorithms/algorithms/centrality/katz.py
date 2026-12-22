from graphblas import Scalar, Vector, binary
from graphblas.core.utils import output_type
from graphblas.semiring import plus_second, plus_times

from .._helpers import as_graph, is_converged, normalize
from ..exceptions import ConvergenceFailure, GraphBlasAlgorithmException

__all__ = ["katz_centrality"]


def katz_centrality(
    G,
    alpha=0.1,
    beta=1.0,
    max_iter=1000,
    tol=1.0e-6,
    nstart=None,
    normalized=True,
    name="katz_centrality",
):
    """How many walks end at each node, each further edge making a walk count for less.

    The values solve `x = alpha * A.T @ x + beta`: a walk of `k` edges counts `alpha**k` times the
    product of its weights and the `beta` of the node it starts from. `beta` is a number, or a
    Vector with a value for every node. The result is a float Vector with an entry for every node,
    scaled so that its squares add up to 1 unless `normalized` is False.

    The search starts from `nstart`, a Vector, or from 0, and stops when a step changes the values
    by less than `n * tol` in total. It raises ConvergenceFailure if `max_iter` steps do not get
    there. No number of steps will if `alpha` is above 1 over the greatest eigenvalue of `A`.
    """
    G = as_graph(G)
    N = len(G)
    if N == 0:
        return Vector(float, name=name)
    x = Vector(float, N, name="x")
    if nstart is None:
        x << 0.0
    else:
        x << nstart
    if output_type(beta) is not Vector:
        b = Scalar.from_value(beta, dtype=float, name="beta")
    else:
        b = beta
        if b.nvals != N:
            raise GraphBlasAlgorithmException("beta must have a value for every node")

    if (iso_value := G.get_property("iso_value")) is not None:
        # Fold iso-value into alpha
        alpha *= iso_value.get(1.0)
        semiring = plus_second[float]
    else:
        semiring = plus_times[float]

    # `AT @ xprev` is many times faster than `xprev @ A`; see `pagerank`
    AT = G.get_property("AT")

    # Power iteration: make up to max_iter iterations
    xprev = Vector(float, N, name="x_prev")
    for _i in range(max_iter):
        xprev, x = x, xprev
        # x << alpha * semiring(AT @ xprev) + beta
        x << semiring(AT @ xprev)
        x *= alpha
        # Accumulate into every node: `x += b` with a Scalar reaches only the product's entries.
        x(binary.plus) << b
        if is_converged(xprev, x, tol):  # sum(abs(xprev - x)) < N * tol
            x.name = name
            if normalized:
                normalize(x, "L2")
            return x
    raise ConvergenceFailure(max_iter)
