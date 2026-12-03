from graphblas import Matrix, Vector, agg, binary, monoid, unary
from graphblas.semiring import plus_times

from .exceptions import GraphBlasAlgorithmException

__all__ = ["simrank_similarity"]

# numpy.allclose's relative tolerance, which NetworkX's convergence test leaves at its default.
_RTOL = 1e-5
# A state this full is held as a bitmap or full matrix rather than a sparse one: sparse
# products with that many entries take far more memory and time.
_DENSE_FRACTION = 1 / 32


class AmbiguousConvergence(GraphBlasAlgorithmException):
    """A step lands so near the convergence threshold that rounding could decide it."""


def _dense(M):
    M.ss.config["sparsity_control"] = ["bitmap", "full"]
    return M


def simrank_similarity(G, importance_factor=0.9, max_iterations=1000, tolerance=1e-4):
    """SimRank by NetworkX's iteration: S = c * P.T @ S @ P with a unit diagonal, from S = I.

    P is the adjacency matrix with each column divided by its count (a node's in-degree, a
    self-loop included), so a node with no in-edge has 0 for every other node. The iteration
    stops at the first step where every entry is within ``tolerance + 1e-5 * |new|`` of the
    step before, NetworkX's ``np.allclose(prev, new, atol=tolerance)``. Returns the similarity
    matrix, with no entry where it is 0, and the index of the last step taken (NetworkX raises
    when that is its last allowed step, even one that converged). `max_iterations` must be at
    least 1, ``importance_factor`` in (-1, 1), so that no entry exceeds 1 in size, and
    `tolerance` at least 0: np.allclose also takes exactly equal entries as close, which
    decides only for a negative or NaN tolerance.

    S stays symmetric, so ``P.T @ S @ P`` is ``Y.T @ P`` with ``Y = S @ P``: two products of
    the state by the sparse P, and the state stays sparse while few pairs are similar.

    The step taken is NetworkX's. Here and in NetworkX each step is within about
    ``2 * n * 2**-53 / (1 - |c|)`` of the exact iteration (two products whose weights sum to
    at most 1, the error of each step shrunk by ``|c|`` in the next), and P is NetworkX's to
    the bit. So the convergence test's largest entry here is within four times that of
    NetworkX's, and a step whose largest entry lands within ``32 * n * 2**-53 / (1 - |c|)``
    of the threshold raises AmbiguousConvergence rather than risk stopping a step apart.
    """
    A = G._A
    n = A.nrows
    identity = Vector.from_scalar(1.0, n, name="ones").diag(name="identity")
    if n == 0:
        return identity, 0
    in_degrees = A.reduce_columnwise(agg.count).new(dtype=float, name="in_degrees")
    in_degrees << unary.minv(in_degrees)
    P = plus_times(unary.one[float](A) @ in_degrees.diag()).new(name="column_normalized")
    c = float(importance_factor)
    margin = 32 * n * 2**-53 / (1 - abs(c))
    dense = False
    new = identity.dup(name="simrank")
    for its in range(max_iterations):
        prev = new
        Y = Matrix(float, n, n, name="half_step")
        new = Matrix(float, n, n, name="simrank")
        if dense:
            _dense(Y)
            _dense(new)
        Y << plus_times(prev @ P)
        new << plus_times(Y.T @ P)
        del Y
        new *= c
        new(identity.S) << identity
        if not dense and new.nvals > _DENSE_FRACTION * n * n:
            dense = True
            _dense(new)
        # prev - new, an entry missing from either taken as 0
        prev << prev.ewise_union(new, binary.minus, 0.0, 0.0)
        largest = max(prev.reduce_scalar(monoid.max).get(), -prev.reduce_scalar(monoid.min).get())
        if largest > tolerance + _RTOL + margin:
            continue  # some entry is off by more than any |new| <= 1 allows
        if largest <= tolerance - margin:
            break
        # Near the threshold: NetworkX's test entry by entry.
        prev << unary.abs(prev)
        scaled = unary.abs(new).new(name="scaled")
        scaled *= _RTOL
        prev(binary.minus) << scaled
        worst = prev.reduce_scalar(monoid.max).get() - tolerance
        if abs(worst) <= margin:
            raise AmbiguousConvergence(
                f"step {its} is within {margin:.1e} of the convergence threshold"
            )
        if worst <= 0:
            break
    return new, its
