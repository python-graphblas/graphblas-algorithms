from graphblas import Vector, binary

from ..algorithms._helpers import as_undirected_graph, float_type, undirected_degrees
from ..algorithms.exceptions import EmptyGraphError
from .graphmatrix import adjacency_matrix
from .laplacianmatrix import row_sums

__all__ = ["bethe_hessian_matrix"]


def bethe_hessian_matrix(G, nodes=None, *, r=None, weighted=True):
    """The matrix `(r**2 - 1) * I - r * A + D`, of use in finding communities.

    The number of its negative eigenvalues estimates how many communities an undirected graph has.
    `A` is the `adjacency_matrix` for the same arguments, and the diagonal matrix `D` holds the sum
    of each of its rows. The result is a float Matrix in which a missing entry is 0.

    By default `r` is the sum of the squared degrees over the sum of the degrees, less 1. It is of
    the whole graph, whatever `nodes` is, and counts edges, not weights. Without edges it has no
    value, and EmptyGraphError is raised.
    """
    G = as_undirected_graph(G, values=False)
    A = adjacency_matrix(G, nodes, weighted=weighted)
    if r is None:
        degrees = undirected_degrees(G)
        if degrees.nvals == 0:
            raise EmptyGraphError("r has no default for a graph without edges")
        r = (degrees @ degrees).get(0) / degrees.reduce().get(0) - 1
    r = float(r)  # an integer `r` would multiply small integer weights in their own type
    # result = (r**2 - 1) * I - r * A + D
    ri = Vector.from_scalar(r**2 - 1.0, A.nrows, float_type(A), name="ri")
    ri += row_sums(A)
    rI = ri.diag(name="bethe_hessian_matrix")
    rI(binary.plus) << binary.times(-r, A)  # rI += -r * A
    return rI
