"""Graphs from arrays of edges and from tables: class methods of `Graph`."""

import warnings
from numbers import Integral

import numpy as np
from graphblas import Matrix, binary, monoid

import graphblas_algorithms as ga

from ._labels import (
    check_not_masked,
    check_pairs,
    is_missing,
    label_array,
    label_rows,
    number_labels,
)
from ._values import AUTO, TWO_WEIGHTS, as_integers, as_operator, as_stored


def _name_of(column, parameter):
    """How an error names an argument: a column of pandas or polars has a name of its own."""
    name = getattr(column, "name", None)
    return parameter if name is None else f"{parameter} (the column {name!r})"


def _row_numbers(ids, name):
    check_not_masked(ids, name)
    ids = np.asarray(ids)
    if ids.ndim != 1:
        raise ValueError(
            f"{name} must be a list or a 1-dimensional array; got {ids.ndim} dimensions"
        )
    if ids.size:
        if ids.dtype.kind not in "iu":
            raise TypeError(
                f"{name} must hold row numbers, which are integers; got {ids.dtype}. To give the "
                "nodes' labels, use `from_edges`"
            )
        if ids.min() < 0:
            raise ValueError(f"{name} has a negative row number: {ids.min()}")
    return ids.astype(np.uint64, copy=False)


def _edge_numbers(values):
    """The values of edges in an array of a type that GraphBLAS has, with none of them rounded."""
    name = _name_of(values, "values")
    check_not_masked(values, name)
    array = np.asarray(values)
    items = None if isinstance(getattr(values, "dtype", None), np.dtype) else values
    if array.dtype == object:  # such as a column of Python numbers
        items = array.tolist()
        array = np.array(items)
    if items is not None:
        array = as_integers(array, items)
    # NumPy gives them all one type. An integer beside a float becomes a float, and `pd.NA` a NaN. A
    # column that had a type before, and has no NaN, lost nothing.
    kind = array.dtype.kind
    if (
        array.ndim
        and items is not None
        and kind not in "biu"
        and (isinstance(items, (list, tuple)) or kind not in "fc" or np.isnan(array).any())
    ):
        _check_items(items, array, name)
    if kind not in "biufc":
        raise TypeError(f"{name} must be numbers; got {array.dtype}")
    return as_stored(array)


def _check_items(items, array, name):
    """Raise for the first of `items` that is not a number, or else not the same one in `array`."""
    rounded = None
    for k, item in enumerate(items):
        if isinstance(item, (float, complex, np.inexact)):
            continue
        if is_missing(item):
            raise ValueError(
                f"{name} has {item!r} at position {k}. Drop the rows without a number, or fill "
                "it in"
            )
        if not isinstance(item, (Integral, np.bool_)):
            raise TypeError(
                f"{name} must be numbers; got {item!r} at position {k}. Convert them, such as to "
                "float, or leave them out"
            )
        if rounded is None:
            # Python compares an integer with a float exactly. NumPy would round it first
            item = int(item)
            kept = -(2**63) <= item < 2**64 if array.dtype == object else array[k].item() == item
            if not kept:
                rounded = k, item
    if rounded is not None:
        k, item = rounded
        raise ValueError(
            f"{name} has the integer {item} at position {k}, which would be rounded: no type of "
            "NumPy's holds all of the values exactly. If that is fine, convert them to float"
        )


def _check_one_column(values):
    """Refuse a table as the values of edges, before its columns are read as one array."""
    shape = getattr(values, "shape", ())
    if len(shape) < 2:
        return
    found = f"an array of {' x '.join(map(str, shape))}"
    if len(columns := list(getattr(values, "columns", ()))):
        found = f"a table with the columns {', '.join(map(repr, columns))}"
    raise ValueError(
        f"values must be one number for each edge, and got {found}. Pass only the column with the "
        "weights. For several weights, make a graph for each"
    )


def _one_each(values, size):
    """An array with a value for each of `size` edges, from one for each or one for all."""
    if values.ndim == 0:
        return np.full(size, values)
    if values.shape != (size,):
        raise ValueError(f"There are {len(values)} values for {size} edges")
    return values


def _edges_to_matrix(source, target, values, n, dup_op):
    def build(values, dup_op):
        return Matrix.from_coo(source, target, values, nrows=n, ncols=n, dup_op=dup_op)

    _check_one_column(values)
    values = _edge_numbers(values)
    if values.ndim == 0 and dup_op is None:
        return build(values[()], None)
    values = _one_each(values, source.size)
    dup_op = as_operator(dup_op)
    op = getattr(dup_op, "parent", dup_op)  # of one with a type
    if op in (monoid.plus, monoid.times):
        op = op.binaryop
    can_wrap = op in (binary.plus, binary.minus, binary.times) and values.dtype.kind in "biu"
    if can_wrap:  # in 64 bits, and not in 8, or as bools, where True and True add up to True
        dup_op = op
        if values.dtype != np.uint64:
            values = values.astype(np.int64)
    A = build(values, binary.any if dup_op is None else dup_op)
    if A.nvals == source.size:
        return A
    if dup_op is not None:
        if can_wrap:
            _check_not_wrapped(A, values, dup_op, build)
        return A
    # An edge is given more than once: harmless if its values agree, so that the least is the
    # greatest. Both skip a NaN, so which values are NaN is compared apart.
    advice = f"Pass {TWO_WEIGHTS}"
    if values.dtype == bool:
        advice = (
            'To count how often it is given, pass `dup_op="plus"` and leave out the values. With '
            "them, it counts the True ones, and an edge without any stays, with a weight of 0"
        )
    parts = [values.real, values.imag] if values.dtype.kind == "c" else [values]
    if values.dtype.kind in "fc" and np.isnan(values).any():
        nans = [np.isnan(vals) for vals in parts]
        parts = [np.where(nan, 0, vals) for vals, nan in zip(parts, nans, strict=True)] + nans
    for vals in parts:
        if not build(vals, binary.min).isequal(build(vals, binary.max)):
            raise ValueError(f"An edge is given more than once with different values. {advice}")
    return A


def _check_not_wrapped(A, values, dup_op, build):
    """Raise OverflowError if what `dup_op` makes of the integers `values` does not fit in `A`."""
    if dup_op is binary.plus and values.size * max(-int(values.min()), int(values.max())) < 2**62:
        return
    floats = build(values.astype(float), dup_op)
    found, about = (X.to_coo(rows=False, columns=False, sort=True)[2] for X in (A, floats))
    # A number that wrapped is off by a multiple of 2**64, and the others by the rounding of floats
    wrapped = np.abs(found - about) > 2**62
    if wrapped.any():
        raise OverflowError(
            f"The values of an edge come to about {about[wrapped][0]:.4g}, which {A.dtype} cannot "
            "hold. Convert the weights to float."
        )


def _check_are_rows(n, n_edges):
    """Say so if the largest row number is far beyond what the edges need, as that of an id is."""
    if n <= 10**7 or n <= 200 * n_edges:  # else at most one node in 100 has an edge
        return
    nodes = f"The largest row number makes this a graph of {n} nodes, for {n_edges} edges"
    advice = "If these are ids, use `from_edges`"
    if n <= 2**60:  # the most that GraphBLAS allows
        advice += f". If they are row numbers, pass `n={n}`"
    if 8 * n > ga.algorithms._chunks._memory():
        raise MemoryError(f"{nodes}, and one number for each does not fit into memory. {advice}")
    warnings.warn(f"{nodes}. {advice}", stacklevel=3)


def from_coo(cls, source, target, values=None, *, n=None, id_to_key=None, dup_op=None, **kwargs):
    """Build a graph from arrays of edges, edge `k` joining `source[k]` and `target[k]`.

    Parameters
    ----------
    source, target : array of int
        Row numbers. An undirected graph needs each edge in one direction only, whichever it is.
    values : array or scalar, optional
        The weight of each edge; bools count as 0 and 1. Without it the graph is unweighted, and
        an edge that is given twice is one edge, unless there is a `dup_op`.
    n : int, optional
        The number of nodes. By default the number of labels, or without labels the largest row
        number plus one, which leaves out any later nodes that have no edges. If that is far more
        than the edges need, it warns, or raises MemoryError if one number for each node does not
        fit into memory. If you give `n`, it does neither.
    id_to_key : sequence, optional
        The label of each node, in row order. By default a node's label is its row number.
    dup_op : str or BinaryOp, optional
        Combines the values of an edge that is given more than once; in an undirected graph
        (u, v) and (v, u) are the same edge. By default it is an error if they differ. "min" keeps
        the smallest, as for lengths, and "plus" adds them up, as for amounts. Without `values` each
        counts 1, so "plus" gives how often an edge is given, and with bools how often it is given
        as True, which can be 0. If integers add up to more than 64 bits hold, it raises
        OverflowError. Any operator in `graphblas.binary` works, or its name.
    **kwargs
        As for the class: `key_to_id`, `weight` and graph attributes.
    """
    check_pairs(source=source, target=target)
    source = _row_numbers(source, "source")
    target = _row_numbers(target, "target")
    if source.shape != target.shape:
        raise ValueError(f"There are {len(source)} sources and {len(target)} targets")
    # Values are weights, bools too, which alone would say "unweighted"
    weight = kwargs.setdefault("weight", None if values is None and dup_op is None else "weight")
    if weight is None and dup_op is not None:
        raise ValueError(
            "dup_op combines the weights of an edge that is given more than once, but `weight` is "
            'None. To count such edges, pass `dup_op="plus"` alone. If it matters only which nodes '
            "are linked, leave out `values` and `dup_op`"
        )
    if values is None:
        values = 1
    elif weight is None:
        dup_op = binary.any  # the values are not kept, so they may differ
    last = int(max(source.max(), target.max())) if source.size else -1
    if n is None:
        labels = id_to_key if id_to_key is not None else kwargs.get("key_to_id")
        n = len(labels) if labels is not None else last + 1
        if labels is None:
            _check_are_rows(n, len(source))
    if last >= n:
        raise ValueError(f"Row number {last} is out of range for {n} nodes")
    if cls.is_directed(None):
        A = _edges_to_matrix(source, target, values, n, dup_op)
    else:
        low, high = np.minimum(source, target), np.maximum(source, target)
        U = _edges_to_matrix(low, high, values, n, dup_op)
        # The two halves share only the diagonal, where they are the same.
        A = binary.first(U | U.T).new()
    return cls(A, id_to_key=id_to_key, assume_symmetric=True, **kwargs)


def from_edges(cls, source, target, values=None, *, nodes=None, dup_op=None, **kwargs):
    """Build a graph from edges between labeled nodes, edge `k` joining `source[k]` and `target[k]`.

    The labels may be names or numbers, such as two columns of a DataFrame. If they are row
    numbers already, `from_coo` is faster. A label in both is one node, so make them differ if
    they are ids of different things: `("buyer", 5)` and `("product", 5)`.

    Parameters
    ----------
    source, target : sequence of labels
        An undirected graph needs each edge in one direction only, whichever it is.
    values : array or scalar, optional
        The weight of each edge; bools count as 0 and 1. Without it the graph is unweighted, unless
        there is a `dup_op`.
    nodes : sequence of labels, optional
        Every node, in the order of the rows. By default the nodes that have an edge, in the order
        they first appear.
    dup_op : str or BinaryOp, optional
        Combines the values of an edge that is given more than once: "min" keeps the smallest, and
        "plus" adds them up, or counts the edges if there are no `values`, as in `from_coo`. By
        default it is an error if they differ.
    **kwargs
        As for the class: `weight` and graph attributes.
    """
    if not kwargs.keys().isdisjoint(["id_to_key", "key_to_id"]):
        raise TypeError("from_edges takes the labels of all nodes as `nodes`")
    source, target, labels = number_ends(source, target)
    if nodes is None:
        kwargs["id_to_key"] = labels
    else:
        nodes = label_array(nodes, "nodes").tolist()
        key_to_id, _ = label_rows(len(nodes), None, nodes)
        if any(map(is_missing, nodes)):
            raise ValueError("nodes has a missing value")
        for label in labels:
            if label not in key_to_id:
                raise ValueError(f"An edge has the node {label!r}, which is not in `nodes`")
        ids = np.fromiter(map(key_to_id.__getitem__, labels), np.int64, len(labels))
        source, target = ids[source], ids[target]
        kwargs["id_to_key"] = nodes
    return cls.from_coo(source, target, values, dup_op=dup_op, **kwargs)


def number_ends(source, target):
    """The ends of the edges as numbers, and the list of labels that they number."""
    check_pairs(source=source, target=target)
    names = _name_of(source, "source"), _name_of(target, "target")
    source, target = label_array(source, names[0]), label_array(target, names[1])
    if len(source) != len(target):
        raise ValueError(f"There are {len(source)} sources and {len(target)} targets")
    # Source and target in turn, which numbers the nodes in the order NetworkX adds them
    ends = np.empty(2 * len(source), source.dtype if source.dtype == target.dtype else object)
    ends[::2], ends[1::2] = source, target
    ids, labels = number_labels(ends)
    if ids.size and ids.min() < 0:
        k, end = divmod(int(ids.argmin()), 2)
        raise ValueError(
            f"{names[end]} has no label at position {k}. Drop the rows without one, or fill it in"
        )
    return ids[::2], ids[1::2], labels


def _in_one_type(A, values):
    """`A` and `values` in one type of integers, if one is uint64 and the other has a sign.

    NumPy and GraphBLAS would make floats of both, and round what is above 2**53, all over `A`.
    """
    types = A.dtype.np_type, values.dtype
    kinds = [t.kind for t in types]
    if np.uint64 not in types or not {*kinds} <= {*"biu"} or not A.nvals or not values.size:
        return A, values
    held = [int(values.min()), int(values.max())]
    for wide in [np.uint64, np.int64] if kinds[0] == "u" else [np.int64, np.uint64]:
        is_kept = np.dtype(wide).kind == kinds[0]
        if not is_kept:
            held += [int(A.reduce_scalar(op).new()) for op in (monoid.min, monoid.max)]
        if np.iinfo(wide).min <= min(held) and max(held) <= np.iinfo(wide).max:
            return A if is_kept else A.dup(wide), values.astype(wide)
    raise OverflowError(
        f"The weights of the graph and the new values go from {min(held)} to {max(held)}, and no "
        "type of integers holds both. Convert the weights of the graph to float: "
        "`G.with_matrix(G.matrix.dup(float))`"
    )


def after_old_edges(G, source, target, labels, values):
    """Those of these edges that `G` has, with the values in `G`, and then these.

    `source` and `target` are numbers of `labels`. Of this order, `from_coo` combines the old value
    of an edge with the new ones as if it had been the first row. `G` comes first, in the type of
    the values if it needs another.
    """
    A = G._A
    _check_one_column(values)
    values = _one_each(_edge_numbers(values), source.size)
    if G._weight is not None:
        A, values = _in_one_type(A, values)
    row = np.fromiter((G._key_to_id.get(label, -1) for label in labels), np.int64, len(labels))
    rows, cols = row[source], row[target]
    both = (rows >= 0) & (cols >= 0)
    rows, cols = rows[both], cols[both]
    if not G.is_directed():
        rows, cols = np.minimum(rows, cols), np.maximum(rows, cols)
    given = Matrix.from_coo(rows, cols, True, nrows=len(G), ncols=len(G))
    rows, cols, old = A.dup(mask=given.S).to_coo()  # a product might change the type of `A`
    if A is not G._A:
        G = G.subgraph_of(A)
    if not old.size:
        return G, source, target, values
    if G._weight is None:
        old = old.astype(values.dtype)  # they are 1 in any type
    number = np.empty(len(G), np.int64)
    number[row[row >= 0]] = np.flatnonzero(row >= 0)
    source = np.concatenate([number[rows], source])
    target = np.concatenate([number[cols], target])
    return G, source, target, np.concatenate([old, values])


def _rows_as_columns(table):
    """A DataFrame with its rows in the order of its columns, which must have the same names."""
    columns, index = list(table.columns), getattr(table, "index", None)  # polars has no index
    n = len(columns)
    if len(table) != n:
        hint = ""
        if index is not None and n == len(table) + 1:
            hint = f". If the first names the rows, start with `table.set_index({columns[0]!r})`"
        raise ValueError(
            "table must have a row and a column for each node; got "
            f"{len(table)} rows and {n} columns{hint}"
        )
    if any(map(is_missing, columns)):
        raise ValueError("table has a column without a name")
    if index is None or (index := list(index)) == columns:
        return table
    key_to_id, _ = label_rows(n, None, columns)
    for name in index:
        if name not in key_to_id:
            raise ValueError(
                f"The rows and the columns must have the same names, but the row {name!r} is no "
                "column. If they are in the same order, set `table.index = table.columns`"
            )
    rows, _ = label_rows(n, None, index)
    return table.iloc[[rows[name] for name in columns]]


def _table_numbers(table, labels):
    """The numbers in a square table, in an array with 0 for what is missing."""
    if type(table).__module__.partition(".")[0] in ("graphblas", "scipy"):
        raise TypeError(
            f"table must be a DataFrame or an array; got {type(table).__name__}. The class itself, "
            "`ga.Graph` or `ga.DiGraph`, takes a Matrix, and `graphblas.io.from_scipy_sparse` "
            "makes one of a SciPy array"
        )
    array = np.asarray(table.filled(0) if np.ma.isMaskedArray(table) else table)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError(
            "table must be a DataFrame or an array with a row and a column for each node; got "
            f"{type(table).__name__} of shape {getattr(table, 'shape', array.shape)}"
        )
    if array.dtype == object:
        # False counts as 0 beside numbers, and leaves a table of bools one of bools
        items = [False if is_missing(item) else item for item in array.ravel().tolist()]
        for k, item in enumerate(items):
            if not isinstance(item, (Integral, float, complex, np.inexact, np.bool_)):
                place = _place(divmod(k, len(array)), labels)
                raise TypeError(f"table must hold numbers, but {place} is {item!r}")
        array = _edge_numbers(items).reshape(array.shape)
    array = _edge_numbers(array)
    if array.dtype.kind in "fc" and (missing := np.isnan(array)).any():
        array = np.where(missing, 0, array)
    return array


def _place(at, labels):
    """How to look up an entry of a table: by the names of a DataFrame, or by row and column."""
    i, j = at
    return f"table[{i}, {j}]" if labels is None else f"table.loc[{labels[i]!r}, {labels[j]!r}]"


def _symmetric(array, labels):
    """`array` if it is symmetric, or a copy that is, if the halves differ only by rounding."""
    if np.array_equal(array, array.T):
        return array
    kind = array.dtype.kind
    rtol = atol = 0
    if kind in "fc":
        # Where numbers were added up, rounding goes with their size, and not with that of the sum
        size = np.abs(array)
        atol = 50 * np.finfo(array.dtype).eps * size.max(where=np.isfinite(size), initial=0)
        rtol = 1e-5 if size.dtype.itemsize == 4 else 1e-12  # as in `check_symmetric`
    rv = array.copy()
    worst = None
    one_way = True
    for i in range(len(array)):
        there, back = array[i, i + 1 :], array[i + 1 :, i]
        rv[i + 1 :, i] = there
        one_way = one_way and not ((there != 0) & (back != 0)).any()
        apart = there != back
        if kind in "fc":
            apart &= ~np.isclose(there, back, rtol=rtol, atol=atol)
        if (ks := np.flatnonzero(apart)).size:
            sizes = np.abs(
                np.subtract(there[ks], back[ks], dtype=complex if kind == "c" else float)
            )
            k = sizes.argmax()
            if worst is None or sizes[k] > worst[0]:
                worst = sizes[k], i, i + 1 + int(ks[k])
    if worst is None:
        return rv
    _, i, j = worst
    there, back = array[i, j].item(), array[j, i].item()
    found = (
        f"The table of an undirected graph must be symmetric, but {_place((i, j), labels)} is "
        f"{there} and {_place((j, i), labels)} is {back}"
    )
    if one_way:
        raise ValueError(
            f"{found}. If it has each edge in one direction only, use "
            "`ga.DiGraph.from_dense(table).to_undirected()`"
        )
    if kind == "b":
        rest = "or `table | table.T` for an edge where either is True"
    else:
        found += f". That is the greatest difference, {abs(there - back):.3g}"
        rest = "or `(table + table.T) / 2` for the mean of the two"
    raise ValueError(f"{found}. Use `ga.DiGraph.from_dense` if the directions differ, {rest}")


def from_dense(cls, table, *, id_to_key=None, **kwargs):
    """Build a graph from a table with a row and a column for each node.

    `table[i, j]` is the weight of the edge i -> j.

    Parameters
    ----------
    table : DataFrame or 2-dimensional array
        There is no edge where it holds 0, NaN or another missing value. What is on the diagonal is
        a self-loop; `G.without_self_loops()` is the graph without them. The table of an undirected
        graph must be symmetric, up to rounding where it holds floats: its two halves may differ
        by about 1e-14 of its greatest number. One of bools makes a graph without weights.

        The columns of a DataFrame name the nodes. Its rows must have the same names, and may be in
        another order.
    id_to_key : sequence, optional
        The label of each node of an array. By default a node's label is its row number.
    **kwargs
        As for the class: `weight` and graph attributes.
    """
    labels = None
    if hasattr(table, "columns"):
        if id_to_key is not None or "key_to_id" in kwargs:
            raise TypeError(
                "The columns of a DataFrame name the nodes. For other names, pass "
                "`table.to_numpy()` and `id_to_key`"
            )
        table = _rows_as_columns(table)
        id_to_key = labels = list(table.columns)
    array = _table_numbers(table, labels)
    if kwargs.get("weight", AUTO) is None:
        array = array != 0
    if not cls.is_directed(None):
        array = _symmetric(array, labels)
    A = Matrix.from_dense(array, missing_value=0)
    return cls(A, id_to_key=id_to_key, assume_symmetric=True, **kwargs)
