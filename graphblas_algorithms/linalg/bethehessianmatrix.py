from graphblas import Vector, binary, unary

from ..algorithms._helpers import as_undirected_graph
from .laplacianmatrix import _laplacian_helper

__all__ = ["bethe_hessian_matrix"]


def bethe_hessian_matrix(G, r=None, nodelist=None, *, name="bethe_hessian_matrix"):
    """The matrix `(r**2 - 1) * I - r * A + D`, of use in finding communities.

    The number of its negative eigenvalues estimates how many communities an undirected graph has.
    `A` holds the weights and the diagonal matrix `D` their sum for each node. The result is a float
    Matrix in which a missing entry is 0. `nodelist` is as for `laplacian_matrix`.

    By default `r` is the sum of the squared degrees over the sum of the degrees, less 1. It is of
    the whole graph, whatever `nodelist` is, and counts edges, not weights. Without edges it raises
    ZeroDivisionError.
    """
    G = as_undirected_graph(G)
    d, A = _laplacian_helper(G, nodelist, is_weighted=True)
    if r is None:
        # NetworkX derives `r` from `G.degree()`, which counts a self-loop at both ends;
        # `degrees+` counts it once.
        degrees = G.get_property("degrees+")
        diag = G.get_property("diag")
        if diag.nvals:
            degrees = binary.plus(degrees | unary.one(diag)).new(name="degrees")
        k = degrees.reduce().get(0)
        k2 = (degrees @ degrees).get(0)
        r = k2 / k - 1
    r = float(r)  # an integer `r` would multiply small integer weights in their own type
    n = A.nrows
    # result = (r**2 - 1) * I - r * A + D
    ri = Vector.from_scalar(r**2 - 1.0, n, name="ri")
    ri += d
    rI = ri.diag(name=name)
    rI(binary.plus) << binary.times(-r, A)  # rI += -r * A
    return rI
