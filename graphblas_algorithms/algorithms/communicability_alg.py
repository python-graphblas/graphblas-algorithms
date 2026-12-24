"""How well walks of all lengths join two nodes, if one of `k` edges counts `1 / k!`.

These sums are the entries of `exp(A)`. Here they are found from sums, products and quotients of
numbers that are not negative, so each keeps its digits, however small it is beside the others. From
eigenvalues, the small ones would get lost in the rounding of the large.
"""

from math import ceil, exp, inf, log, log2, sqrt

import numpy as np
from graphblas import Matrix, Vector, binary, monoid, unary
from graphblas.semiring import plus_times
from scipy.special import gammaln

from ._bfs import walk
from ._chunks import check_dense
from ._helpers import as_undirected_graph
from .components._labels import weak_labels

__all__ = ["communicability"]

# The logarithm of about the greatest number of a float, and of one over the least with all digits
LARGEST = 700
# How many times as long a number takes in a product of a dense matrix by a sparse one, beside one
# of two dense ones, and up to how many nodes the calls to GraphBLAS take longer than the numbers
_SPARSE, _SMALL = 8, 200


def communicability(G):
    """How well the walks between every two nodes of a small graph join them.

    It is the number of walks from one node to the other, where a walk of `k` edges counts `1 / k!`,
    so many short ones make it large. The answer is a symmetric float Matrix, `exp(A)` for the
    matrix `A` of the graph. The diagonal has the `subgraph_centrality`. There is no entry if no
    walk joins two nodes, or if they are so far apart, some 170 edges, that it is below 1e-307.

    Edge values are not used. A self-loop can be a step of a walk. It takes some 40 bytes for each
    pair of nodes, so 10,000 nodes need 4 GB. If nodes have some 700 neighbors or more, the values
    can be too large for a float, and OverflowError is raised.
    """
    G = as_undirected_graph(G)
    return Matrix.from_dense(exponential(G), missing_value=0, name="communicability")


def exponential(G):
    """The dense array `exp(A)`, where `A` has a 1 for each edge of the undirected `G`."""
    # Two nodes of a component are at most twice as far apart as the farthest from one of them
    level, _ = walk(G, np.unique(weak_labels(G)).astype(np.uint64))
    X = _exponential(G, 1, 2 * level.reduce(monoid.max).get(0))
    X /= 2
    X = X + X.T  # exactly symmetric
    X[X < 1e-307] = 0  # where a float has fewer digits
    return X


def diagonal_of_exponential(G, *, minus=0):
    """The diagonal of `exp(A - minus)`, from the squares in `exp((A - minus) / 2)`.

    Each is at least `exp(-minus)`, so this takes fewer terms than small entries elsewhere need.
    """
    X = _exponential(G, 2, 0, minus=minus)
    return _check_finite(np.einsum("ij,ij->i", X, X))


def _exponential(G, divisor, far, *, minus=0):
    """`exp((A - minus) / divisor)`, with all digits also for nodes that are `far` edges apart."""
    n = len(G)
    check_dense(n, n, 42)  # as measured
    A, greatest = edges_as_ones(G)
    greatest /= divisor
    longest = longest_walk(greatest, min(gammaln(far + 1), LARGEST))

    # `exp(A)` is `exp(A / parts)` to the power of `parts`. Squares take less than the terms they
    # save in a dense graph, but each doubles the rounding, so no more parts than edges in a walk.
    def terms(times):
        parts = 2**times
        return min(longest, longest_walk(longest / parts, log(parts)))

    def cost(times):
        product = n * n if isinstance(A, np.ndarray) else A.nvals * _SPARSE
        return terms(times) * product + times * n * n

    # Row `i` of `X` is multiplied by `scale[i]`. What tails of a graph add to an entry can be less
    # than a float can hold on the way, even if a large clique between them makes up for that later.
    def log_scale(times):
        return min(LARGEST / 2, LARGEST - greatest / 2**times)

    def fits(times):
        k = terms(times)
        steps = min(far, k)
        least = gammaln(k - steps + 1) - gammaln(k + 1) - steps * times * log(2)
        return greatest / 2**times < LARGEST and least + log_scale(times) > -LARGEST

    times = min(filter(fits, range(int(log2(longest)) + 1)), key=cost)
    parts = 2**times
    scale = np.full(n, exp(log_scale(times)))
    start = np.diag(scale)
    X = start.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(terms(times), 0, -1):
            X /= k * parts * divisor
            X = add_product(start, X, A)
        X *= exp(-minus / divisor / parts)
        for _ in range(times):
            before = scale
            scale = exp(LARGEST / 2) / np.maximum(X.sum(axis=1) / before, 1)
            X *= (scale / before)[:, None]
            X = X @ X.T  # symmetric, and each row and column is multiplied
            X /= scale
        X /= scale[:, None]
    return _check_finite(X)


def _check_finite(numbers):
    if not numbers.max(initial=0) < inf:  # nor NaN, from inf times 0
        raise OverflowError(
            "The numbers of walks are too large for a float, as nodes have some 700 neighbors or "
            "more. `subgraph_centrality(G, normalized=True)` works for such a graph"
        )
    return numbers


def edges_as_ones(G):
    """The matrix of `G` with a 1.0 for each edge, and no less than its greatest eigenvalue.

    It is a sparse Matrix or, if products take less then, a dense array.
    """
    A = unary.one[float](G.get_property("A")).new()
    n = len(G)
    # For any positive `x` it is at most the greatest of `(A @ x) / x` (Collatz and Wielandt), which
    # comes close to it with these steps. In a star, which takes many, the other bound is as good.
    x = Vector.from_scalar(1.0, n)
    for _ in range(10):
        x(binary.plus) << plus_times(A @ x)
    greatest = binary.truediv(plus_times(A @ x).new() & x).new().reduce(monoid.max).get(0)
    greatest = max(min(greatest, sqrt(A.nvals)), 1)
    is_sparse = n > _SMALL and A.nvals * _SPARSE < n * n
    return A if is_sparse else A.to_dense(0.0), greatest


def longest_walk(greatest, digits):
    """The most edges of a walk that adds to a sum which may be as small as `exp(-digits)`.

    There are at most `greatest**k` walks of `k` edges between two nodes, and each adds `1 / k!`.
    """
    k = np.arange(ceil(greatest), 10 * ceil(greatest) + 1000)
    return int(k[np.argmax(k * log(greatest) - gammaln(k + 1) + digits < -40)])


def add_product(C, X, Y):
    """`C + X @ Y` as an array, all of them dense arrays, but one factor may be a sparse Matrix."""
    if isinstance(X, np.ndarray) and isinstance(Y, np.ndarray):
        result = X @ Y
        result += C
        return result
    X, Y = (Matrix.from_dense(Z) if isinstance(Z, np.ndarray) else Z for Z in (X, Y))
    result = Matrix.from_dense(C)
    result(binary.plus) << plus_times(X @ Y)
    return result.to_dense()
