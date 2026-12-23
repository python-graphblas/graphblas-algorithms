"""What `Graph.get_property` computes from a graph's matrix, by name.

A name that ends in "+" includes self-loops, and one that ends in "-" leaves them out. In a graph
without self-loops the two are one object.

- "A", "AT", "offdiag", "diag": the matrix, its transpose, its entries off the diagonal and on it.
- "U+", "U-", "L+", "L-": its upper and lower triangles.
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

from graphblas import binary, dtypes, monoid, op, select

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
_NONNEGATIVE_DTYPES = {dtypes.BOOL, dtypes.UINT8, dtypes.UINT16, dtypes.UINT32, dtypes.UINT64}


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
    A = G.get_property("A" if sign == "+" else "offdiag")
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
    dtype = G._A.dtype
    if dtype in _NONNEGATIVE_DTYPES or dtype._is_udt:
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
    "A": lambda G: G._A,
    "AT": lambda G: G._A.T.new(name="AT") if G.is_directed() else G._A,
    "diag": lambda G: G._A.diag(name="diag"),
    "has_self_edges": lambda G: G.get_property("diag").nvals > 0,
    "offdiag": lambda G: (
        select.offdiag(G._A).new(name="offdiag") if G.get_property("has_self_edges") else G._A
    ),
    "has_negative_diagonal": lambda G: _is_negative(G, "min_diagonal"),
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
