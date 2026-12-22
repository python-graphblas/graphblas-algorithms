from graphblas import Vector, binary, unary

from .laplacianmatrix import _laplacian_helper

__all__ = ["bethe_hessian_matrix"]


def bethe_hessian_matrix(G, r=None, nodelist=None, *, name="bethe_hessian_matrix"):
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
