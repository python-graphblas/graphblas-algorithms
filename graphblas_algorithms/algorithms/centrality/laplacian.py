from graphblas import Vector, binary, monoid, unary
from graphblas.semiring import plus_times

__all__ = ["laplacian_centrality"]


def laplacian_centrality(G, *, normalized=True):
    """How much the Laplacian energy of an undirected graph drops when each node is removed.

    The energy is the sum of the squared eigenvalues of the Laplacian `D - A`. With `normalized`,
    each drop is a fraction of the energy, NaN where the energy is 0. Self-loops do not count.
    """
    # The energy is the sum of the squares of the entries of `D - A`. Removing node `i` takes out
    # its row and its column, and takes `abs(A[i, j])` from the degree of each neighbor `j`.
    A = G.get_property("offdiag")
    n = A.nrows
    degrees = Vector(float, n, name="degrees")
    degrees << 0
    degrees(binary.plus) << A.reduce_rowwise(monoid.plus[float])
    squares = degrees.dup(name="squares")
    squares << binary.times(degrees & degrees)
    squares(binary.plus) << binary.pow[float](A, 2).new().reduce_rowwise(monoid.plus)
    energy = squares.reduce(monoid.plus).get(0.0)
    result = squares.dup(name="laplacian_centrality")
    weights = unary.abs(A).new() if G.get_property("has_negative_edges-") else A
    result(binary.plus) << 2 * plus_times[float](weights @ degrees).new()
    if normalized:
        result << binary.truediv(result, energy)
    return result
