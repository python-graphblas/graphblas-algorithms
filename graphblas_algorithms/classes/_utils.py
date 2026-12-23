import sys
from collections import defaultdict
from collections.abc import ItemsView, Iterable, KeysView, Mapping, MutableSet, Set
from contextlib import suppress
from itertools import chain, count, pairwise
from numbers import Integral

import numpy as np
from graphblas import Matrix, Scalar, Vector, binary, dtypes, monoid, select, unary
from graphblas.core.utils import output_type

from ._properties import ALIASES, compute_property


class NodeKeyError(KeyError):
    """The KeyError of a node that a graph does not have, which is `args[0]`."""

    def __str__(self):
        return f"{self.args[0]!r} is not a node of the graph"


class Labels(dict):
    """`key_to_id` of a graph with labels: a dict that says what is wrong with a missing key."""

    __slots__ = ()

    def __missing__(self, key):
        raise NodeKeyError(key)


class _IdKeys(KeysView):
    """`IdLabels.keys()`, which compares with another without a look at each node."""

    __slots__ = ()
    __hash__ = None

    def __eq__(self, other):
        if isinstance(other, _IdKeys):
            return len(self) == len(other)
        if isinstance(other, Set):
            return len(self) == len(other) and set(self) == other
        return NotImplemented

    def isdisjoint(self, other):
        if isinstance(other, _IdKeys):
            return not (self and other)
        return set(self).isdisjoint(other)


class _IdItems(ItemsView):
    """`IdLabels.items()`."""

    __slots__ = ()

    def __iter__(self):
        ids = range(len(self))
        return zip(ids, ids, strict=True)


class IdLabels(Mapping):
    """`key_to_id` of a graph built without labels: `{0: 0, 1: 1, ...}`, computed, not stored."""

    __slots__ = ("_n",)
    __hash__ = None

    def __init__(self, n):
        self._n = n

    def __getitem__(self, key):
        # As in a dict: 3, 3.0 and np.int64(3) hash and compare equal, so they are one key.
        i = hash(key)
        if 0 <= i < self._n and key == i:
            return i
        raise NodeKeyError(key)

    def __contains__(self, key):
        i = hash(key)
        return 0 <= i < self._n and key == i

    def __iter__(self):
        return iter(range(self._n))

    def __len__(self):
        return self._n

    # `Mapping` would read these a node at a time, in Python: 30 times as long as a dict takes
    def keys(self):
        return _IdKeys(self)

    def values(self):
        return range(self._n)

    def items(self):
        return _IdItems(self)

    def copy(self):
        """The labels in a dict, which can take more."""
        ids = range(self._n)
        return dict(zip(ids, ids, strict=True))

    def ids_of(self, nodes):
        """The ids of `nodes`, a collection, read at once if all are ints that are here."""
        if set(map(type, nodes)) <= {int}:
            try:
                ids = np.fromiter(nodes, np.int64, len(nodes))
            except OverflowError:
                return None
            return ids[(ids >= 0) & (ids < self._n)].astype(np.uint64)
        return None

    def __eq__(self, other):
        if isinstance(other, IdLabels):
            return self._n == other._n
        return super().__eq__(other)


def _name_of(column, parameter):
    """How an error names an argument: a column of pandas or polars has a name of its own."""
    name = getattr(column, "name", None)
    return parameter if name is None else f"{parameter} (the column {name!r})"


def _check_not_masked(array, name):
    """NumPy would use what is under the mask."""
    if np.ma.is_masked(array):
        raise ValueError(f"{name} has masked entries. Drop those rows, or fill them in")


def _label_array(labels, name):
    """The labels in an array of our own: of integers if they are, or else of Python objects."""
    if isinstance(labels, (Mapping, set, frozenset)):
        raise TypeError(f"{name} must be a sequence of labels; got {type(labels).__name__}")
    if (ndim := getattr(labels, "ndim", 1)) != 1:
        hint = (
            "One column of a DataFrame is `df['name']`"
            if hasattr(labels, "columns")
            else "If each row is a name, give a list of tuples: "
            f"`list(map(tuple, {name}.tolist()))`"
        )
        raise ValueError(f"{name} must have 1 dimension; got {ndim}. {hint}")
    _check_not_masked(labels, name)
    if hasattr(labels, "__array__"):  # also a pandas Series, whose items are slow to iterate over
        array = np.asarray(labels)
        if array.dtype.kind not in "mM":  # for dates, the items as they are
            return array.copy() if array.dtype.kind in "iu" else array.astype(object)
    labels = list(labels)
    return np.fromiter(labels, object, len(labels))


def label_rows(n, key_to_id, id_to_key):
    """`(key_to_id, id_to_key)` for `n` nodes; the second is None when it can wait.

    `key_to_id` is in the order of the rows, which makes that the order of the graph's nodes. So
    a matrix or an array that has a row for each id has them in node order, as in NetworkX.
    """
    if key_to_id is not None and id_to_key is not None:
        raise TypeError("Pass key_to_id or id_to_key, not both")
    if key_to_id is not None:
        if not isinstance(key_to_id, Mapping):
            raise TypeError(
                "key_to_id must map each label to its row, as a dict does; got "
                f"{type(key_to_id).__name__}. Pass labels in the order of the rows as `id_to_key`"
            )
        if len(key_to_id) != n:
            raise ValueError(f"key_to_id has {len(key_to_id)} labels for {n} nodes")
        if isinstance(key_to_id, IdLabels):
            return key_to_id, None
        rows = list(key_to_id.values())
        if rows == list(range(n)) and set(map(type, rows)) <= {int}:  # 0.0 is equal to 0
            return Labels(key_to_id), None  # a caller may change theirs
        in_order = Labels(zip(sorted(key_to_id, key=key_to_id.get), range(n), strict=True))
        if in_order != key_to_id:
            raise ValueError(f"key_to_id must map the labels to the rows 0 to {n - 1}, once each")
        return in_order, None
    if id_to_key is None:
        return IdLabels(n), None
    if len(id_to_key) != n:
        raise ValueError(f"id_to_key has {len(id_to_key)} labels for {n} nodes")
    id_to_key = _label_array(id_to_key, "id_to_key").tolist()
    key_to_id = Labels(zip(id_to_key, range(n), strict=True))
    if len(key_to_id) != n:
        twice = next(key for i, key in enumerate(id_to_key) if key_to_id[key] != i)
        raise ValueError(f"The label {twice!r} is given to more than one node")
    return key_to_id, id_to_key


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
        A = unary.one(A).new(dtypes.INT64)
    elif A.dtype == dtypes.BOOL:
        # NetworkX adds bools as 0 and 1; GraphBLAS has no sum of them.
        A = A.dup(dtypes.INT64)
    if A.nrows == 0:
        # SuiteSparse 10.5 cannot add up the rows of some matrices that have none.
        A = Matrix(A.dtype, 0, 0)
    return A, weight


def _holds_ones(A):
    """Whether `A` has no entries, or SuiteSparse knows that all of them are the integer 1.

    Not if it is BOOL, even without entries: GraphBLAS cannot add or multiply those.
    """
    if not A.nvals:
        return A.dtype != dtypes.BOOL
    return A.dtype == dtypes.INT64 and A.ss.is_iso and A.ss.iso_value == 1


def check_fits(values, dtype):
    """Raise as NumPy does for a list if the integer type `dtype` cannot hold a number in `values`.

    `astype` and GraphBLAS would wrap it: 300 as a uint8 is 44.
    """
    dtype = np.dtype(dtype)
    if dtype.kind in "iu" and values.size and not np.can_cast(values.dtype, dtype):
        np.array([values.min().item(), values.max().item()], dtype)


def check_symmetric(A, *, values):
    """Raise ValueError unless `A` is symmetric; without `values`, only its structure must be."""
    if values:
        same = binary.eq(A & A.T).new()
        if same.nvals == A.nvals and same.reduce_scalar(monoid.land).get(True):
            return
    elif binary.pair(A & A.T).new().nvals == A.nvals:
        return
    T = A.T.new()
    lone = A.dup(mask=~T.S)
    if lone.nvals:
        rows, cols, _ = lone.to_coo(values=False)
        i, j = rows[0], cols[0]
        found = f"A[{i}, {j}] is an edge and A[{j}, {i}] is not"
    else:
        apart = select.valueeq(same, False).new()
        rows, cols, ours = A.dup(mask=apart.S).to_coo(sort=True)
        theirs = T.dup(mask=apart.S).to_coo(rows=False, columns=False, sort=True)[2]
        k = 0
        if ours.dtype.kind in "fc":
            # The product of the same numbers in another order can differ in the last digits, and
            # a NaN is not equal to itself.
            rtol = 1e-5 if np.finfo(ours.dtype).eps > 1e-10 else 1e-12  # 32 or 64 bits
            wrong = ~np.isclose(ours, theirs, rtol=rtol, atol=0, equal_nan=True)
            if not wrong.any():
                return
            k = wrong.argmax()
        i, j = rows[k], cols[k]
        found = f"A[{i}, {j}] is {ours[k]} and A[{j}, {i}] is {theirs[k]}"
    raise ValueError(
        f"The matrix of an undirected graph must be symmetric, but {found}. Use `DiGraph(A)` for a "
        "directed graph, or `DiGraph(A).to_undirected()` to drop the directions. If it has weights "
        "for both, `to_undirected(dup_op=graphblas.binary.plus)` adds them."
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
    return G._cacheit("structure", lambda: _without_weight(G))


def _without_weight(G):
    rv = G._of(G._A, None, G._key_to_id)
    rv.graph.update(G.graph)
    rv._node_attrs = G._node_attrs  # not a copy: this graph is cached, and `G`'s may be set later
    return rv


################
# Classmethods #
################


def _sole_edge_attribute(G):
    """The attribute every edge of the NetworkX graph `G` carries, or None if no edge has data."""
    data = [datadict for nbrs in G._adj.values() for datadict in nbrs.values()]
    attrs = set().union(*data)
    if len(attrs) > 1:
        raise NotImplementedError(
            "A GraphBLAS matrix holds one value per edge, so it cannot carry the edge "
            f"attributes {sorted(attrs, key=str)}. `from_networkx` makes a graph with one of them"
        )
    if attrs and not all(data):
        raise NotImplementedError(
            f"Some edges carry {next(iter(attrs))!r} and some carry nothing; a GraphBLAS matrix "
            "has no value that means 'no attribute here'. `from_networkx` makes it 1"
        )
    return next(iter(attrs), None)


def _is_undirected_view_of_directed(G):
    """Whether the NetworkX graph `G` is `D.to_undirected(as_view=True)`, or a view of one."""
    if G.is_directed():
        return False
    while (G := getattr(G, "_graph", None)) is not None:
        if G.is_directed():
            return True
    return False


def _adjacency(G, key_to_id, weight, dtype, default=1):
    """The adjacency Matrix of the NetworkX graph `G`, read from its dicts a row at a time.

    `nx.to_scipy_sparse_array` is slower for most graphs, and stores an undirected self-loop of
    weight `w` as `w + w - w`, which is NaN for inf.
    """
    rows = [G._adj[u] for u in key_to_id]
    indptr = np.cumsum([0, *map(len, rows)], dtype=np.uint64)
    nnz = int(indptr[-1])
    if nnz == 0:
        return Matrix(float if dtype is None else dtype, len(rows), len(rows))
    cols = np.fromiter(map(key_to_id.__getitem__, chain.from_iterable(rows)), np.uint64, nnz)
    if weight is None:
        values = 1
    else:
        # NumPy refuses NaN and inf where `dtype` is an integer type; `from_csr` would cast them
        np_type = None if dtype is None else dtypes.lookup_dtype(dtype).np_type
        values = np.array(
            [data.get(weight, default) for row in rows for data in row.values()], np_type
        )
        if values.dtype.kind not in "biufc" or values.ndim > 1:
            _raise_for_an_edge(G, weight, default)
    A = Matrix.from_csr(indptr, cols, values, dtype, ncols=len(rows))
    if A.dtype._is_udt:
        raise TypeError(f"GraphBLAS has no type for numbers like {values.flat[0]!r}")
    return A


def _raise_for_an_edge(G, weight, default):
    """Name the first edge of the NetworkX graph `G` whose weight is not a number."""
    for u, v, data in G.edges(data=True):
        value = data.get(weight, default)
        array = np.asarray(value)
        if array.dtype.kind not in "biufc" or array.ndim:
            if weight not in data:
                raise TypeError(
                    f"The edge ({u!r}, {v!r}) has no {weight!r}, and {default!r} in place of it is "
                    "not a number"
                )
            try:
                float(value)  # so not for None, of which NumPy makes a NaN
                fix = "give `dtype=float` to convert it"
            except (TypeError, ValueError, OverflowError):
                fix = "give the edge a number"
            raise TypeError(
                f"The {weight!r} of the edge ({u!r}, {v!r}) is {value!r}, which is not a number "
                f"that GraphBLAS has a type for. For `from_networkx`, {fix}, or `weight=None` to "
                "leave the weights out"
            )


def _read_node_attrs(G, names):
    """`{attribute: {node: value}}` of the NetworkX graph `G`: `names` of them, or all if True."""
    if names is not True:
        names = [names] if isinstance(names, str) else list(names)
    node_attrs = {}
    for node, data in G.nodes(data=True):
        for name in data if names is True else names:
            if name in data:
                node_attrs.setdefault(name, {})[node] = data[name]
    return node_attrs


def from_networkx(cls, G, weight="weight", dtype=None, node_attrs=True):
    """Convert a NetworkX graph.

    `weight` names the edge attribute to read as the weights, of type `dtype` if it is given. As in
    NetworkX, an edge without it weighs 1. With `weight=None`, or if no edge has a "weight", the
    graph has no weights. Other edge attributes are left out without a word, so name yours if it is
    called something else. It is an error if no edge has the one you name.

    `node_attrs` names the node attributes to keep: all of them by default, and `()` for none. The
    attributes of the graph itself, such as its name, are always kept.
    """
    rv = convert_networkx(cls, G, weight, dtype, node_attrs)
    if weight not in {None, "weight"} and rv._weight is None and rv._A.nvals:
        attrs = set().union(*(data for _, _, data in G.edges(data=True)))
        found = f"They have {', '.join(sorted(map(repr, attrs)))}" if attrs else "They have none"
        raise ValueError(f"No edge has the attribute {weight!r}. {found}")
    return rv


def convert_networkx(cls, G, weight, dtype=None, node_attrs=(), default=1):
    """`from_networkx` as NetworkX's functions read a graph: every edge is 1 if none has `weight`.

    If only some lack it, `default` is their value. `weight` may be `PRESERVE`.
    """
    if G.is_multigraph():
        raise NotImplementedError("A GraphBLAS matrix holds one edge from a node to another")
    if weight is PRESERVE:
        weight = _sole_edge_attribute(G)
    elif weight is not None and not any(
        weight in datadict for nbrs in G._adj.values() for datadict in nbrs.values()
    ):
        # NetworkX reads a missing attribute as 1, so this is the unweighted graph; naming the
        # attribute would write it into every edge of a graph rebuilt from this one.
        weight = None
    if weight is not None and _is_undirected_view_of_directed(G):
        raise NotImplementedError(
            "An undirected view of a directed graph can have two weights for one edge: use "
            "`G.to_undirected()`, which picks one"
        )
    key_to_id = {k: i for i, k in enumerate(G)}
    rv = cls._of(_adjacency(G, key_to_id, weight, dtype, default), weight, key_to_id)
    if G.is_directed() and not rv.is_directed():
        raise TypeError(
            f"{cls.__name__} is undirected and the given graph is directed: use "
            "DiGraph.from_networkx, or pass nx.Graph(G) to ignore the directions"
        )
    if node_attrs:
        rv._node_attrs = _read_node_attrs(G, node_attrs)
    rv.graph.update(G.graph)
    return rv


def _row_numbers(ids, name):
    _check_not_masked(ids, name)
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
    _check_not_masked(values, name)
    array = np.asarray(values)
    items = None if isinstance(getattr(values, "dtype", None), np.dtype) else values
    if array.dtype == object:  # such as a column of Python numbers
        items = array.tolist()
        array = np.array(items)
    # NumPy makes one type of them all: a float of an integer beside a float, and NaN of `pd.NA`. A
    # column that has a type, and no NaN, lost nothing.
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
    if array.dtype == np.float16:  # GraphBLAS starts at 32 bits
        array = array.astype(np.float32)
    return array.astype(array.dtype.newbyteorder("="), copy=False)


def _check_items(items, array, name):
    """Raise for the first of `items` that is not a number, or else not the same one in `array`."""
    rounded = None
    for k, item in enumerate(items):
        if isinstance(item, (float, complex, np.inexact)):
            continue
        if _is_missing(item):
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


def _edges_to_matrix(source, target, values, n, dup_op):
    def build(values, dup_op):
        return Matrix.from_coo(source, target, values, nrows=n, ncols=n, dup_op=dup_op)

    array = _edge_numbers(values)
    if array.ndim == 0:
        if dup_op is None:
            return build(values, None)
        values = np.full(source.shape, values)  # to combine, such as to count equal edges
    else:
        values = array
    if values.shape != source.shape:
        raise ValueError(f"There are {len(values)} values for {len(source)} edges")
    if (
        getattr(dup_op, "name", dup_op) in {"plus", "times"}
        and values.dtype.kind in "biu"
        and values.dtype != np.uint64
    ):
        values = values.astype(np.int64)  # as bools, True and True add up to True
    A = build(values, binary.any if dup_op is None else dup_op)
    if dup_op is not None or A.nvals == source.size:
        return A
    # An edge is given more than once: harmless if its values agree, so that the least is the
    # greatest. Both skip a NaN, so which values are NaN is compared apart.
    parts = [values.real, values.imag] if values.dtype.kind == "c" else [values]
    if values.dtype.kind in "fc" and np.isnan(values).any():
        nans = [np.isnan(vals) for vals in parts]
        parts = [np.where(nan, 0, vals) for vals, nan in zip(parts, nans, strict=True)] + nans
    for vals in parts:
        if not build(vals, binary.min).isequal(build(vals, binary.max)):
            raise ValueError(
                "An edge is given more than once with different values; pass `dup_op`, such as "
                "`graphblas.binary.plus`, to combine them"
            )
    return A


def from_coo(cls, source, target, values=None, *, n=None, id_to_key=None, dup_op=None, **kwargs):
    """Build a graph from arrays of edges, edge `k` joining `source[k]` and `target[k]`.

    Parameters
    ----------
    source, target : array of int
        Row numbers. An undirected graph needs each edge in one direction only, whichever it is.
    values : array or scalar, optional
        The weight of each edge; bools count as 0 and 1. Without it the graph is unweighted.
    n : int, optional
        The number of nodes. By default the number of labels, or without labels the largest row
        number plus one, which leaves out any later nodes that have no edges.
    id_to_key : sequence, optional
        The label of each node, in row order. By default a node's label is its row number.
    dup_op : BinaryOp, optional
        Combines the values of an edge that is given more than once; in an undirected graph
        (u, v) and (v, u) are the same edge. By default it is an error if they differ. With
        `values=1`, `graphblas.binary.plus` counts how often each edge is given, and with bools
        how often it is given as True.
    **kwargs
        As for the class: `key_to_id`, `weight` and graph attributes.
    """
    check_pairs(source=source, target=target)
    source = _row_numbers(source, "source")
    target = _row_numbers(target, "target")
    if source.shape != target.shape:
        raise ValueError(f"There are {len(source)} sources and {len(target)} targets")
    if values is None:
        values = 1
        dup_op = None  # an edge given twice is one edge
        kwargs.setdefault("weight", None)
    else:
        kwargs.setdefault("weight", "weight")  # bools too, which alone would say "unweighted"
    last = int(max(source.max(), target.max())) if source.size else -1
    if n is None:
        labels = id_to_key if id_to_key is not None else kwargs.get("key_to_id")
        n = len(labels) if labels is not None else last + 1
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


def _is_missing(label):
    try:
        if label != label:  # noqa: PLR0124 (NaN is not equal to itself)
            return True
    except TypeError:  # pandas.NA cannot say
        return True
    return label is None


def _number_labels(labels):
    """The number of each label, and the labels in order: numbered as they first appear."""
    if (pd := sys.modules.get("pandas")) is not None:
        # Faster than a dict: twice for strings, and 20 times for integers
        ids, unique = pd.factorize(labels)
        return ids, unique.tolist()  # the number of a missing label is -1
    key_to_id = defaultdict(count().__next__)
    ids = np.fromiter(map(key_to_id.__getitem__, labels.tolist()), np.int64, len(labels))
    unique = list(key_to_id)
    if labels.dtype == object and any(missing := [_is_missing(label) for label in unique]):
        ids[np.isin(ids, np.flatnonzero(missing))] = -1
    return ids, unique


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
        The weight of each edge; bools count as 0 and 1. Without it the graph is unweighted.
    nodes : sequence of labels, optional
        Every node, in the order of the rows. By default the nodes that have an edge, in the order
        they first appear.
    dup_op : BinaryOp, optional
        Combines the values of an edge that is given more than once, as in `from_coo`. By default
        it is an error if they differ.
    **kwargs
        As for the class: `weight` and graph attributes.
    """
    if not kwargs.keys().isdisjoint(["id_to_key", "key_to_id"]):
        raise TypeError("from_edges takes the labels of all nodes as `nodes`")
    check_pairs(source=source, target=target)
    names = _name_of(source, "source"), _name_of(target, "target")
    source, target = _label_array(source, names[0]), _label_array(target, names[1])
    if len(source) != len(target):
        raise ValueError(f"There are {len(source)} sources and {len(target)} targets")
    # Source and target in turn, which numbers the nodes in the order NetworkX adds them
    ends = np.empty(2 * len(source), source.dtype if source.dtype == target.dtype else object)
    ends[::2], ends[1::2] = source, target
    ids, labels = _number_labels(ends)
    if ids.size and ids.min() < 0:
        k, end = divmod(int(ids.argmin()), 2)
        raise ValueError(
            f"{names[end]} has no label at position {k}. Drop the rows without one, or fill it in"
        )
    if nodes is None:
        kwargs["id_to_key"] = labels
    else:
        nodes = _label_array(nodes, "nodes").tolist()
        key_to_id, _ = label_rows(len(nodes), None, nodes)
        if any(map(_is_missing, nodes)):
            raise ValueError("nodes has a missing value")
        for label in labels:
            if label not in key_to_id:
                raise ValueError(f"An edge has the node {label!r}, which is not in `nodes`")
        ids = np.fromiter(map(key_to_id.__getitem__, labels), np.int64, len(labels))[ids]
        kwargs["id_to_key"] = nodes
    return cls.from_coo(ids[::2], ids[1::2], values, dup_op=dup_op, **kwargs)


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
    if any(map(_is_missing, columns)):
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
        items = [False if _is_missing(item) else item for item in array.ravel().tolist()]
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


##############
# Properties #
##############


def id_to_key(self):
    """The label of each row, in a sequence."""
    if self._id_to_key is None:
        if isinstance(self._key_to_id, IdLabels):
            self._id_to_key = range(len(self._key_to_id))
        else:
            self._id_to_key = list(self._key_to_id)
    return self._id_to_key


###########
# Methods #
###########


def get_property(self, name, *, mask=None):
    """The property `name` of the graph, computed once; `_properties.py` lists the names."""
    name = ALIASES.get(name, name)
    rv = self._cacheit(name, compute_property, self, name)
    return rv if mask is None else rv.dup(mask=mask)


def get_properties(self, names, *, mask=None):
    """The properties in `names`, a list or a string with spaces between them."""
    if isinstance(names, str):
        names = names.split()
    return [self.get_property(name, mask=mask) for name in names]


def dict_to_vector(self, d, *, dtype=None, name=None):
    if d is None:
        return None
    key_to_id = self._key_to_id
    # NetworkX looks up each node, and so does not notice other keys
    items = {key_to_id[key]: val for key, val in d.items() if key in key_to_id}
    return Vector.from_dict(items, dtype, size=len(self), name=name)


def list_to_vector(self, nodes, *, values=True):
    if nodes is None:
        return None
    if isinstance(values, Iterable):
        check_pairs(nodes=nodes, values=values)
    return Vector.from_coo(self.list_to_ids(nodes), values, size=len(self))


def list_to_mask(self, nodes):
    return None if nodes is None else self.list_to_vector(nodes).S


def list_to_ids(self, nodes):
    """The row number of each of `nodes`: a list of labels, or a Vector.

    A Vector stands for the nodes that it has an entry for, but False means not in the set. This is
    how algorithms return sets.
    """
    return None if nodes is None else ids_of(self._key_to_id, nodes)


def ids_of(key_to_id, nodes):
    """The id of each of `nodes`. Raises TypeError if `nodes` is a node itself."""
    if output_type(nodes) is Vector:
        if nodes.size != (n := len(key_to_id)):
            raise ValueError(f"The Vector has size {nodes.size}, but the graph has {n} nodes")
        if nodes.dtype == dtypes.BOOL:
            nodes = select.valuene(nodes, False).new()
        return nodes.to_coo(values=False)[0]
    check_many(key_to_id, nodes)
    if isinstance(nodes, np.ndarray) and nodes.ndim == 1 and nodes.dtype.kind in "iuU":
        are_ids = isinstance(key_to_id, IdLabels) and nodes.dtype.kind != "U"
        if are_ids and (nodes.size == 0 or (nodes.min() >= 0 and nodes.max() < len(key_to_id))):
            return nodes.astype(np.uint64)
        nodes = nodes.tolist()  # a dict finds Python's numbers and strings faster than NumPy's
    if isinstance(key_to_id, IdLabels):
        nodes = list(nodes)
        ids = key_to_id.ids_of(nodes)
        if ids is not None and len(ids) == len(nodes):
            return ids
    return np.fromiter(map(key_to_id.__getitem__, nodes), np.uint64)


def check_many(key_to_id, nodes):
    """Refuse one node in place of a list: the items of a string or a tuple may be nodes too."""
    is_one = has_label(key_to_id, nodes) and not (isinstance(nodes, str) and len(nodes) == 1)
    if is_one or not isinstance(nodes, Iterable):
        hint = f". For one node, give [{nodes!r}]" if is_one else ""
        raise TypeError(f"Expected a list of nodes; got {nodes!r}{hint}")


def check_pairs(**lists):
    """Refuse a set where lists are read together, entry by entry. A view of a dict has an order."""
    for nodes in lists.values():
        if isinstance(nodes, MutableSet | frozenset) or output_type(nodes) is Vector:
            names = " and ".join(lists)
            kind = type(nodes).__name__
            raise TypeError(f"{names} are read as pairs, in order: give lists, not {kind}")


def has_label(key_to_id, label):
    try:
        return label in key_to_id
    except TypeError:  # unhashable
        return False


def keys_by_id(self):
    """The nodes in an object array, each at its id: `keys[ids]` is faster than a dict lookup."""
    return self._cacheit("keys_by_id", lambda: np.fromiter(self, object, len(self)))


def to_edges(self):
    """The edges in three arrays, `source, target, values`, as `from_edges` takes them.

    The first two hold labels. An undirected edge is there once. `values` is None for a graph
    without weights. The arrays leave out the nodes without edges, so to make the same graph
    again, use `from_edges(*G.to_edges(), nodes=list(G))`.

    For row numbers in place of labels, use `G.matrix.to_coo()`.
    """
    A = self._A if self.is_directed() else self.get_property("U+")
    rows, cols, values = A.to_coo(values=self._weight is not None, sort=True)
    if isinstance(self._key_to_id, IdLabels):
        return rows.astype(np.int64), cols.astype(np.int64), values
    keys = self.keys_by_id()
    if set(map(type, keys)) == {int}:
        with suppress(OverflowError):
            keys = keys.astype(np.int64)
    return keys[rows], keys[cols], values


def list_to_keys(self, indices):
    if indices is None:
        return None
    id_to_key = self.id_to_key
    return [id_to_key[idx] for idx in indices]


def set_to_vector(self, nodes, *, ignore_extra=False):
    if nodes is None:
        return None
    ids = None
    if ignore_extra and output_type(nodes) is not Vector:
        if not isinstance(nodes, set):
            nodes = set(nodes)
        if isinstance(self._key_to_id, IdLabels):
            ids = self._key_to_id.ids_of(nodes)
        if ids is None:
            nodes = nodes & self._key_to_id.keys()
    if ids is None:
        ids = self.list_to_ids(nodes)
    return Vector.from_coo(ids, True, size=len(self))


def vector_to_dict(self, v, *, mask=None, fill_value=None, values_are_keys=False):
    """`v` as a dict by node, with `fill_value` at the nodes (of `mask`, if given) it lacks.

    If the values are row numbers, `values_are_keys=True` gives the nodes of those rows.
    """
    _check_size(self, v)
    if mask is not None:
        if fill_value is not None:
            v = v.dup()  # not into the caller's
            v(mask, binary.first) << fill_value
        fill_value = None
    ids, values = v.to_coo()
    if fill_value is None or len(ids) == len(self):
        others = {}
    else:
        others = dict.fromkeys(self.id_to_key, fill_value)
    return _by_node(others, ids, values, self.id_to_key, values_are_keys)


def matrix_to_dicts(self, A, *, fill_value=None, values_are_keys=False):
    """`A` as a dict of dicts by node, as `vector_to_dict` makes one of each row.

    Without a `fill_value`, a node whose row is empty is left out. An entry takes about 60 bytes.
    """
    n = len(self)
    if A.shape != (n, n):
        raise ValueError(
            f"The Matrix is {A.nrows} x {A.ncols}, and the graph has {n} nodes. If each row "
            "answers for a source or a seed, `G.vector_to_dict(A[i, :])` has row `i`"
        )
    id_to_key = list(self)  # so that all rows have the same objects as keys, also for a range
    others = {} if fill_value is None else dict.fromkeys(id_to_key, fill_value)
    indptr, ids, values = A.to_csr()
    return {
        node: _by_node(others, ids[i:j], values[i:j], id_to_key, values_are_keys)
        for node, (i, j) in zip(id_to_key, pairwise(indptr.tolist()), strict=True)
        if i < j or fill_value is not None
    }


def vector_to_list(self, v):
    _check_size(self, v)
    return self.list_to_keys(v.to_coo(values=False, sort=True)[0].tolist())


def _by_node(others, ids, values, id_to_key, values_are_keys):
    """A copy of the dict `others` with `values` at the nodes of `ids`, which are in order."""
    values = values.tolist()  # Python's numbers, as `json` refuses NumPy's
    if values_are_keys:
        values = [id_to_key[value] for value in values]
    if len(ids) == len(id_to_key):
        return dict(zip(id_to_key, values, strict=True))
    rv = others.copy()
    rv.update(zip(map(id_to_key.__getitem__, ids.tolist()), values, strict=True))
    return rv


def _check_size(self, v):
    """Refuse what is not a Vector, or is one of another graph, whose labels are not these."""
    if (kind := output_type(v)) is not Vector:
        hint = ". Take one row of it, as in `S[i, :]`" if kind is Matrix else ""
        raise TypeError(f"Expected a Vector; got {kind.__name__}{hint}")
    if v.size != len(self):
        raise ValueError(f"The Vector has size {v.size}, and the graph has {len(self)} nodes")


def _node_dict(v, id_to_key, fill_value=None, values_are_keys=False):
    """`v` as a dict of Python numbers by node; `fill_value` stands in for the entries it lacks."""
    indices, values = v.to_coo(sort=False)
    keys = [id_to_key[index] for index in indices.tolist()]
    values = values.tolist()
    if values_are_keys:
        values = [id_to_key[value] for value in values]
    if fill_value is None or len(keys) == v.size:
        return dict(zip(keys, values, strict=True))
    rv = dict.fromkeys(id_to_key, fill_value)
    rv.update(zip(keys, values, strict=True))
    return rv


def vector_to_nodemap(self, v, *, mask=None, fill_value=None, values_are_keys=False):
    """`v` as a dict by node, with `fill_value` at the nodes (of `mask`, if given) it lacks."""
    from .nodemap import NodeMap

    _check_size(self, v)
    if mask is not None:
        if fill_value is not None:
            v = v.dup()  # not into the caller's
            v(mask, binary.first) << fill_value
        fill_value = None
    id_to_key = self.id_to_key  # not `self` in the closure: the answer must not hold the graph
    return NodeMap(v, lambda: _node_dict(v, id_to_key, fill_value, values_are_keys))


def vector_to_set(self, v):
    _check_size(self, v)
    return set(self.list_to_keys(v.to_coo(values=False, sort=False)[0].tolist()))


def matrix_to_nodenodemap(self, A, *, fill_value=None, values_are_keys=False):
    """`A` as a dict of dicts by node, as `vector_to_nodemap` makes one of each row.

    Without a `fill_value`, a node whose row is empty is left out.
    """
    from .nodemap import LazyDict, NodeNodeMap

    n = len(self)
    if A.shape != (n, n):
        raise ValueError(
            f"The Matrix is {A.nrows} x {A.ncols}, and the graph has {n} nodes. If each row "
            "answers for a source or a seed, `G.vector_to_nodemap(A[i, :].new())` has row `i`"
        )
    id_to_key = self.id_to_key

    def row(index):
        return LazyDict(
            lambda: _node_dict(A[index, :].new(), id_to_key, fill_value, values_are_keys)
        )

    def rows():
        if fill_value is not None:
            indices = range(A.nrows)
        else:
            indices = A.reduce_rowwise(monoid.any).to_coo(values=False)[0].tolist()
        return {id_to_key[index]: row(index) for index in indices}

    return NodeNodeMap(A, rows)


def import_networkx(name):
    """The networkx module, for `G.<name>`."""
    try:
        import networkx as nx
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"G.{name} needs NetworkX (pip install networkx). Without it, list(G), G[node] and "
            "G.matrix read the graph",
            name="networkx",
        ) from exc
    return nx


def to_networkx(self, edge_attribute=AUTO):
    """Materialize as a NetworkX graph.

    The values are written under `edge_attribute`, by default the attribute they were read
    from. With None, or by default for an unweighted graph, the edges carry no data.
    """
    nx = import_networkx("to_networkx")
    if edge_attribute is AUTO:
        edge_attribute = self._weight
    if self.is_directed():
        G = nx.DiGraph()
        A = self._A
    else:
        G = nx.Graph()
        A = self.get_property("L+")
    G.add_nodes_from(self._key_to_id)
    for name, column in self._node_attrs.items():
        for node, value in column.items():
            G.nodes[node][name] = value
    id_to_key = self.id_to_key
    rows, cols, vals = A.to_coo(values=edge_attribute is not None)
    rows = (id_to_key[row] for row in rows.tolist())
    cols = (id_to_key[col] for col in cols.tolist())
    if edge_attribute is None:
        G.add_edges_from(zip(rows, cols, strict=True))
    else:
        # `tolist()` gives Python scalars; NetworkX rejects a numpy scalar in a result.
        G.add_weighted_edges_from(
            zip(rows, cols, vals.tolist(), strict=True), weight=edge_attribute
        )
    G.graph.update(self.graph)
    return G


def _finish(value):
    """Have SuiteSparse do now what it would leave for the first read of `value`.

    It may leave rows unsorted, new entries unmerged and a hypersparse matrix without its index,
    and whoever reads first writes them. Threads that do that at once crash or spoil the matrix,
    so this runs before a second thread can see it.
    """
    if isinstance(value, (Matrix, Vector, Scalar)):
        value.wait()
    elif isinstance(value, tuple):
        for item in value:
            _finish(item)


def _cacheit(self, key, func, *args, **kwargs):
    cache = self._cache  # one dict throughout: another thread may call `clear_cache`
    if key in cache:
        return cache[key]
    rv = func(*args, **kwargs)
    _finish(rv)
    return cache.setdefault(key, rv)  # the first thread's, if two computed it


def subgraph_of(self, A, indices=None, *, weight=AUTO, cls=None):
    """The graph of `A`, whose nodes are this graph's (at `indices`), with this graph's data.

    `weight` is what the values of `A` are, by default what this graph's are. The result is a
    `cls`, by default what this graph is.
    """
    key_to_id = self._key_to_id
    if indices is not None:
        key_to_id = {key: i for i, key in enumerate(self.list_to_keys(indices))}
    rv = (cls or self)._of(A, self._weight if weight is AUTO else weight, key_to_id)
    rv.graph.update(self.graph)
    rv._node_attrs = {
        name: {node: column[node] for node in rv if node in column}
        for name, column in self._node_attrs.items()
    }
    return rv


def _relabeled(self, labels, A=None):
    """The graph of `A`, or of this one's matrix, with this graph's data and other `labels`.

    There is a label for each node of this graph. Of nodes with the same one, which `A` must have
    as one, the last gives its data.
    """
    if isinstance(labels, IdLabels):
        key_to_id = labels
    else:
        key_to_id = {label: i for i, label in enumerate(dict.fromkeys(labels))}
    rv = self._of(self._A if A is None else A, self._weight, key_to_id)
    rv.graph.update(self.graph)
    old = dict(zip(labels, self, strict=True)) if self._node_attrs else {}
    rv._node_attrs = {
        name: {label: column[node] for label, node in old.items() if node in column}
        for name, column in self._node_attrs.items()
    }
    return rv
