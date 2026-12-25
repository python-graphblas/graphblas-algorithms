from graphblas import Vector, binary, monoid
from graphblas.semiring import plus_times

from .._helpers import as_undirected_graph, check_real

__all__ = ["laplacian_centrality"]


def laplacian_centrality(G, *, weighted=True, normalized=True):
    """How much the Laplacian energy of an undirected graph drops when each node is removed.

    A float Vector with an entry for every node. The energy is the sum of the squared eigenvalues of
    the Laplacian `D - A`, where `A` has the weights, or 1 for each edge of a graph without them.
    With `normalized`, each drop is a fraction of the energy, NaN where the energy is 0. Self-loops
    do not count.

    `weighted=False` leaves out the weights, so each edge counts as 1.
    """
    G = as_undirected_graph(G, weighted=weighted)
    check_real(G._A, "The edge weights")
    # The energy is the sum of the squares of the entries of `D - A`. Removing node `i` takes out
    # its row and its column, and takes `A[i, j]` from the degree of each neighbor `j`.
    A = G.get_property("offdiag")
    n = A.nrows
    degrees = Vector(float, n, name="degrees")
    degrees << 0
    degrees(binary.plus) << A.reduce_rowwise(monoid.plus[float])
    squares = degrees.dup(name="squares")
    squares << binary.times(degrees & degrees)
    # Without weights each value is 1, which is its own square
    A2 = A if G._weight is None else binary.times[float](A & A).new()
    squares(binary.plus) << A2.reduce_rowwise(monoid.plus)
    energy = squares.reduce(monoid.plus).get(0.0)
    result = squares.dup(name="laplacian_centrality")
    result(binary.plus) << 2 * plus_times[float](A @ degrees).new()
    if normalized:
        result << binary.truediv(result, energy)
    return result
