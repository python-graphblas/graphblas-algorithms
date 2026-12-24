"""What `Graph.get_property` computes from a graph's matrix, by name.

A name that ends in "+" includes self-loops, and one that ends in "-" leaves them out. In a graph
without self-loops the two are one object.

- "A", "AT", "offdiag", "diag": the matrix, its transpose, its entries off the diagonal and on it.
  Take the first three for products. They are sparse, where `G._A` may be a bitmap.
- "U+", "U-", "L+", "L-": its upper and lower triangles.
- "one_way": each edge of an undirected graph once, for products that count triangles (`one_way`).
- "degrees+", "degrees-": the number of entries in each row.
- "row_degrees+", "column_degrees+", "total_degrees+" and "-": out-degrees, in-degrees, their sum.
- "recip_degrees+", "recip_degrees-": each node's edges whose reverse is an edge too.
  "total_recip+" and "total_recip-" are their sums.
- "has_self_edges", "has_negative_edges+", "has_negative_edges-", "has_negative_diagonal": bools.
- "iso_value": the value every entry holds, or None. "is_iso": whether there is one.
- "plus_rowwise+", "plus_columnwise+", "max_element+", "min_diagonal": a reduction by any operator,
  of rows, of columns, of all the values, or of the diagonal.
"""

import functools

import graphblas as gb
import numpy as np
from graphblas import Matrix, binary, monoid, op, select

ALIASES = {
    "degrees+": "count_rowwise+",
    "degrees-": "count_rowwise-",
    "row_degrees+": "count_rowwise+",
    "row_degrees-": "count_rowwise-",
    "column_degrees+": "count_columnwise+",
    "column_degrees-": "count_columnwise-",
}
# Finding an operator by name can take a millisecond, more than reducing a small graph with it.
_operator = functools.cache(op.from_string)


def compute_property(G, name):
    if name in _PROPERTIES:
        return _PROPERTIES[name](G)
    if name.endswith("_diagonal"):
        opname = name.removesuffix("_diagonal")
        check_real(G._A, "The edge weights")
        return G.get_property("diag").reduce(_operator(opname)).new(name=name)
    base, sign = name[:-1], name[-1]
    if sign not in "+-":
        raise KeyError(name)
    if sign == "-" and not G.get_property("has_self_edges"):
        return G.get_property(f"{base}+")
    if base in _SIGNED_PROPERTIES:
        return _SIGNED_PROPERTIES[base](G, sign)
    return _reduction(G, base, sign)


def _reduction(G, base, sign):
    """`base` is an operator and what to reduce with it, as in "plus_rowwise"."""
    opname, _, over = base.rpartition("_")
    if opname in {"min", "max"}:  # what a shortest path asks for first
        check_real(G._A, "The edge weights")
    A = G._A if sign == "+" else G.get_property("offdiag")
    if over == "rowwise":
        expr = A.reduce_rowwise(_operator(opname))
    elif over == "element":
        expr = A.reduce_scalar(_operator(opname))
    elif over != "columnwise":
        raise KeyError(f"{base}{sign}")
    elif not G.is_directed():
        return G.get_property(f"{opname}_rowwise{sign}")
    else:
        expr = A.reduce_columnwise(_operator(opname))
    return expr.new(name=f"{base}{sign}")


def check_real(x, name):
    """GraphBLAS makes complex values real by dropping the imaginary parts, without a word."""
    if x.dtype.np_type.kind == "c":
        raise TypeError(f"{name} must be real numbers, not complex")


_SPARSE = {"sparse", "hypersparse"}


def as_sparse(A):
    """`A`, or a sparse copy of it if it is so full that SuiteSparse stores it in another way.

    A product by a bitmap can take 50 times as long, whatever the method. The copy takes as long as
    one to three products by a vector, and 4 bytes for an entry beside its value. `A` itself is left
    as it is, for it may be the caller's.
    """
    if gb.backend != "suitesparse" or A.ss.format.startswith(("sparse", "csr", "csc", "hyper")):
        return A
    A = A.dup(name=A.name)
    A.ss.config["sparsity_control"] = _SPARSE
    return A


def new_sparse(expr, dtype=None, *, name=None):
    """`expr.new(dtype, name=name)`, a Matrix, stored as sparse however full it is.

    It is never a bitmap on the way, as in `as_sparse(expr.new())`, which takes twice the memory.
    There is no `mask`, for a product under one needs `axb_options`.
    """
    dtype = expr.dtype if dtype is None else dtype
    C = Matrix(dtype, expr.nrows, expr.ncols, name=name)
    if gb.backend == "suitesparse":
        C.ss.config["sparsity_control"] = _SPARSE
    C << expr
    return C


def one_way(A, degrees):
    """The edges of the undirected graph `A`, without self-loops, each in one direction.

    No three edges make a cycle, so a product finds each triangle once. Only the structure counts.
    `degrees` has the number of entries in each row of `A`.

    Where a few nodes have many edges, each edge leads to its end with more edges. Then no row has
    more than `sqrt(A.nvals)` entries, and products read the long rows less often. To make that takes
    as long as some 10 more entries read for each edge, so other graphs get their lower triangle.
    """
    _, d = degrees.to_coo()
    d = d.astype(float)
    total = d.sum()
    # The mean degree at the ends of edges is `d @ d / total`, and that of the nodes `total / d.size`
    if d.size * (d @ d) <= total * (3 * total + 20 * d.size):
        return new_sparse(select.tril(A, -1), name="one_way")
    indptr, cols, _ = A.to_csr()
    counts = np.diff(indptr).astype(np.int64)
    rank = counts * A.nrows - np.arange(A.nrows)  # the lower number wins a tie
    keep = rank[cols] > np.repeat(rank, counts)
    indptr = np.concatenate([[0], np.cumsum(keep)])[indptr]
    return as_sparse(Matrix.from_csr(indptr, cols[keep], True, ncols=A.ncols, name="one_way"))


def _iso_value(G):
    # `A.ss.is_iso` is how A is stored, and a matrix built from a list of equal values is not iso.
    A = G._A
    if not A.nvals:
        return None
    if A.ss.is_iso:
        return A.ss.iso_value
    if A.dtype.name.startswith("FC"):  # no min or max for complex values
        value = A.reduce_scalar(monoid.any).new()
    else:
        value, high = G.get_properties("min_element+ max_element+")
        if value.value != high.value:
            return None
    # Also settles NaN, which a min and a max reduction skip.
    return value if select.valuene(A, value).new().nvals == 0 else None


def _is_negative(G, least):
    """Whether the property `least`, a minimum, is below 0."""
    if G._A.dtype.np_type.kind in "uV":  # unsigned, or a type that the user defined
        return False
    return G.get_property(least).get(0) < 0


def _recip_degrees(G, sign):
    A = G.get_property("A" if sign == "+" else "offdiag")
    AT = G._cache.get("AT", G._A.T)
    return binary.pair[int](A & AT).reduce_rowwise().new(name=f"recip_degrees{sign}")


def _total_degrees(G, sign):
    out_degrees, in_degrees = G.get_properties(f"row_degrees{sign} column_degrees{sign}")
    return (out_degrees + in_degrees).new(name=f"total_degrees{sign}")


_PROPERTIES = {
    "A": lambda G: as_sparse(G._A),
    "AT": lambda G: (new_sparse(G._A.T, name="AT") if G.is_directed() else G.get_property("A")),
    "diag": lambda G: G._A.diag(name="diag"),
    "has_self_edges": lambda G: G.get_property("diag").nvals > 0,
    "offdiag": lambda G: (
        new_sparse(select.offdiag(G._A), name="offdiag")
        if G.get_property("has_self_edges")
        else G.get_property("A")
    ),
    "has_negative_diagonal": lambda G: _is_negative(G, "min_diagonal"),
    "one_way": lambda G: one_way(G.get_property("offdiag"), G.get_property("degrees-")),
    "iso_value": _iso_value,
    "is_iso": lambda G: G.get_property("iso_value") is not None,
}
_SIGNED_PROPERTIES = {
    "U": lambda G, sign: select.triu(G._A, 0 if sign == "+" else 1).new(name=f"U{sign}"),
    "L": lambda G, sign: select.tril(G._A, 0 if sign == "+" else -1).new(name=f"L{sign}"),
    "has_negative_edges": lambda G, sign: _is_negative(G, f"min_element{sign}"),
    "recip_degrees": _recip_degrees,
    "total_degrees": _total_degrees,
    "total_recip": lambda G, sign: G.get_property(f"recip_degrees{sign}").reduce().get(0),
}
