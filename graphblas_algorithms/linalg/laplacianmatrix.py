from graphblas import binary, monoid, unary

__all__ = [
    "laplacian_matrix",
    "normalized_laplacian_matrix",
]


def _laplacian_helper(G, nodelist=None, is_weighted=False):
    if G.is_multigraph():
        is_weighted = True  # XXX
    A = G._A
    if nodelist is not None:
        ids = G.list_to_ids(nodelist)
        A = A[ids, ids].new()
        if not is_weighted:
            A << unary.one(A)
        d = A.reduce_rowwise(monoid.plus).new()
    elif is_weighted:
        d = G.get_property("plus_rowwise+")
    else:
        # NetworkX's D is the row sums: on a DiGraph the out-degrees ("degrees+" is undirected).
        d = G.get_property("row_degrees+" if G.is_directed() else "degrees+")
        A = unary.one(A).new()
    return d, A


def laplacian_matrix(G, nodelist=None, is_weighted=False, *, name="laplacian_matrix"):
    d, A = _laplacian_helper(G, nodelist, is_weighted)
    D = d.diag(name="D")
    return (D - A).new(name=name)


def normalized_laplacian_matrix(
    G, nodelist=None, is_weighted=False, *, name="normalized_laplacian_matrix"
):
    d, A = _laplacian_helper(G, nodelist, is_weighted)
    # A node whose weights sum to zero is left out of the scaling, which zeroes its row and
    # column; NetworkX takes its 1 / sqrt(0) as 0. So is a node whose weights sum to +inf,
    # whose 1 / sqrt(inf) is 0: NetworkX's sparse diagonal drops the zero, and with it the
    # node's row and column. A sum that is NaN or below zero gives NaN, which stays.
    d_invsqrt = unary.sqrt(d.select("!=", 0).new()).new(name="d_invsqrt")
    d_invsqrt << unary.minv(d_invsqrt)
    d_invsqrt = d_invsqrt.select("!=", 0).new(name="d_invsqrt")

    # Calculate: A_weighted = D_invsqrt @ A @ D_invsqrt
    A_weighted = d_invsqrt.outer(d_invsqrt).new(mask=A.S, name=name)
    A_weighted *= A
    # Alt (no idea which implementation is better)
    # D_invsqrt = d_invsqrt.diag(name="D_invsqrt")
    # A_weighted = (D_invsqrt @ A).new(name=name)
    # A_weighted @= D_invsqrt

    # NetworkX's diagonal is d_invsqrt * d * d_invsqrt, which is 1 here, or NaN with a NaN
    # d_invsqrt even where the node has no self-loop.
    d_invsqrt << binary.times(d_invsqrt, 0.0)
    d_invsqrt << binary.plus(d_invsqrt, 1.0)
    D = d_invsqrt.diag(name="D")
    A_weighted << D - A_weighted
    return A_weighted
