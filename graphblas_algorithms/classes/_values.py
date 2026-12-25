"""The values of a graph's matrix: which it may hold, and which a call sees."""

from functools import reduce

import numpy as np
from graphblas import Matrix, binary, dtypes, monoid, select

from ._properties import rowwise


class _Sentinel:
    """A value for an argument that names an edge attribute, where any object could be a name."""

    def __init__(self, name):
        self._name = name

    def __repr__(self):
        return self._name


# In this package's calls: whatever values the graph holds
PRESERVE = _Sentinel("PRESERVE")
# The default of a public argument, whose docstring says what it stands for
AUTO = _Sentinel("AUTO")


def edge_values(A, weight):
    """`A` and the name of the edge attribute its values are, for a graph made with `weight`.

    A graph without a weight holds the integer 1 for every edge, so no algorithm can take other
    values for weights.
    """
    if weight is AUTO:
        weight = None if A.dtype == dtypes.BOOL else "weight"
    if weight is None and not _holds_ones(A):
        structure = A.S
        A = Matrix(dtypes.INT64, A.nrows, A.ncols)
        A(structure) << 1  # `unary.one` needs numba for strings and records
    elif A.dtype == dtypes.BOOL:
        # NetworkX adds bools as 0 and 1; GraphBLAS has no sum of them.
        A = A.dup(dtypes.INT64)
    if A.nvals == 0:
        # SuiteSparse 10.5 may still list rows, as in a product with a matrix without entries, and
        # then has sums for them. It cannot add up the rows of some matrices that have none.
        A.clear()
    return A, weight


def _holds_ones(A):
    """Whether `A` has no entries, or SuiteSparse knows that all of them are the integer 1.

    Not if it is BOOL, even without entries: GraphBLAS cannot add or multiply those.
    """
    if not A.nvals:
        return A.dtype != dtypes.BOOL
    return A.dtype == dtypes.INT64 and A.ss.is_iso and A.ss.iso_value == 1


def as_integers(array, items):
    """`array`, made of the list `items`, or those as uint64 if they are integers and it is not.

    NumPy makes floats of 2**63 beside a smaller integer, and uint64 holds both.
    """
    if array.dtype != float or array.ndim != 1 or not array.size:
        return array
    if array.min() < 0 or not array.max() >= 2**63:
        return array
    if not all(isinstance(item, (int, np.integer, np.bool_)) for item in items):
        return array
    return np.array(items, np.uint64)


def as_stored(array):
    """The numbers of `array` in a type that GraphBLAS has: float16 becomes float32."""
    if array.dtype.type is np.float16:
        array = array.astype(np.float32)
    return array.astype(array.dtype.newbyteorder("="), copy=False)


def joint_dtype(*parts):
    """The type that holds the numbers of all `parts`, Matrices or arrays.

    GraphBLAS and NumPy take floats for uint64 with a signed type, and round what is above 2**53.
    This takes int64 or uint64, whichever holds the numbers, or raises OverflowError. If both do,
    the first part decides, so that a graph that is counted on keeps its type. Beside floats,
    integers become floats, and one that would be rounded raises OverflowError.
    """
    found = [dtypes.lookup_dtype(part.dtype) for part in parts]
    unsigned = [part for part, t in zip(parts, found, strict=True) if t == dtypes.UINT64]
    signed = [part for part, t in zip(parts, found, strict=True) if t.np_type.kind == "i"]
    if not unsigned or not signed or not {t.np_type.kind for t in found} <= {*"iu"}:
        dtype = reduce(dtypes.unify, found)
        if dtype.np_type.kind in "fc":  # of 64 bits if the integers have 32 or more
            for part in unsigned + signed:
                _check_exact(part)
        return dtype
    most = max(_extreme(part, "max") for part in unsigned)
    least = min(_extreme(part, "min") for part in signed)
    if most < 2**63 and (least < 0 or found[0].np_type.kind == "i"):
        return dtypes.INT64
    if least >= 0:
        return dtypes.UINT64
    raise OverflowError(
        f"The weights go from {least} to {most}, and no type of integers holds both. {_TO_FLOAT}"
    )


_TO_FLOAT = (
    "If rounding is fine, convert all integers to float: `G.with_matrix(G.matrix.dup(float))`"
)


def _check_exact(part):
    """Raise OverflowError if a float cannot hold an integer in `part`, such as 2**53 + 1."""
    if max(-int(_extreme(part, "min")), int(_extreme(part, "max"))) <= 2**53:
        return
    if not isinstance(part, np.ndarray):
        part = part.to_coo(rows=False, columns=False)[2]
    big = part[(part < -(2**53)) | (part > 2**53)]
    # A float holds 53 bits, not counting the zeros at the end
    rounded = big[np.abs(big // (big & -big)) > 2**53]
    if rounded.size:
        raise OverflowError(
            f"The weight {rounded[0]} would be rounded, since other weights are floats. {_TO_FLOAT}"
        )


def _extreme(part, name):
    if isinstance(part, np.ndarray):
        return getattr(part, name)(initial=0)  # it may be empty, and 0 fits both
    return part.reduce_scalar(getattr(monoid, name)).get(0)


def check_fits(values, dtype):
    """Raise as NumPy does for a list if the integer type `dtype` cannot hold a number in `values`.

    `astype` and GraphBLAS would wrap it: 300 as a uint8 is 44.
    """
    dtype = np.dtype(dtype)
    if dtype.kind in "iu" and values.size and not np.can_cast(values.dtype, dtype):
        np.array([values.min().item(), values.max().item()], dtype)


# What to do about two weights for one edge, to follow "pass" in an error
TWO_WEIGHTS = (
    '`dup_op="min"` to keep the smallest, as for lengths or times, or `dup_op="plus"` to add them '
    "up, as for amounts or capacities"
)


def as_operator(dup_op):
    """The operator that `dup_op` names, or `dup_op` if it is no name."""
    if dup_op is sum:
        dup_op = "sum"  # GraphBLAS knows Python's `min` and `max`
    if not isinstance(dup_op, str):
        return dup_op
    try:
        return binary.from_string(dup_op)  # "+" is plus
    except ValueError as exc:  # such as "sum"
        raise ValueError(
            f"dup_op={dup_op!r} is not an operator of graphblas.binary. Pass {TWO_WEIGHTS}. "
            'Without values, `dup_op="plus"` counts the edges'
        ) from exc


def check_symmetric(A, *, values):
    """Raise ValueError unless `A` is symmetric; without `values`, only its structure must be."""
    if values and not A.dtype._is_udt:
        same = binary.eq(A & A.T).new()
        if same.nvals == A.nvals and same.reduce_scalar(monoid.land).get(True):
            return
        apart = select.valueeq(same, False).new()
    else:
        apart = binary.pair(A & A.T).new()
        if apart.nvals == A.nvals and not values:
            return
        # GraphBLAS compares strings and records only with numba, so NumPy does it below
    T = A.T.new()
    lone = A.dup(mask=~T.S)
    if lone.nvals:
        rows, cols, _ = rowwise(lone).to_coo(values=False)
        i, j = rows[0], cols[0]
        found = f"A[{i}, {j}] is an edge and A[{j}, {i}] is not"
    else:
        rows, cols, ours = rowwise(A.dup(mask=apart.S)).to_coo()
        theirs = rowwise(T.dup(mask=apart.S)).to_coo(rows=False, columns=False)[2]
        if ours.dtype.kind in "fc":
            # The product of the same numbers in another order can differ in the last digits, and
            # a NaN is not equal to itself.
            rtol = 1e-5 if np.finfo(ours.dtype).eps > 1e-10 else 1e-12  # 32 or 64 bits
            wrong = ~np.isclose(ours, theirs, rtol=rtol, atol=0, equal_nan=True)
        else:
            wrong = ours != theirs
        wrong = np.nonzero(wrong)[0]  # the edges, also if each value is an array
        if not wrong.size:
            return
        k = wrong[0]
        i, j = rows[k], cols[k]
        found = f"A[{i}, {j}] is {ours[k]} and A[{j}, {i}] is {theirs[k]}"
    raise ValueError(
        f"The matrix of an undirected graph must be symmetric, but {found}. Use `DiGraph(A)` for a "
        "directed graph, or `DiGraph(A).to_undirected()` to drop the directions. If the two "
        f"directions have different weights, also pass {TWO_WEIGHTS}"
    )


def drop_unrequested_values(G, weight):
    """`G` as a call that asked for `weight` may see it: its values only if `weight` names them.

    A graph holds one set of values and the name of their attribute, `G._weight`. A call for
    another attribute, or for None, gets a weight of 1 on every edge, as NetworkX reads a missing
    attribute. `PRESERVE` is for the wrappers that rebuild their input and so want whatever
    values it holds.
    """
    if weight is PRESERVE or G._weight is None or G._weight == weight:
        return G
    if G._cacheit("holds_ones", lambda: _holds_ones(G._A)):
        return G  # so that what it remembers serves every call
    rv = G._cacheit("structure", lambda: G._of(G._A, None, G._key_to_id))
    # Not copies, as `rv` is there for later calls too, and the data of `G` can change
    rv.graph, rv._node_attrs = G.graph, G._node_attrs
    return rv
