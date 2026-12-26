"""The labels of a graph's nodes, and the rows they stand for."""

import sys
from collections import defaultdict
from collections.abc import ItemsView, Iterable, KeysView, Mapping, MutableSet, Set
from itertools import count

import numpy as np
from graphblas import Vector, dtypes, select
from graphblas.core.utils import output_type, values_to_numpy_buffer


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
        if isinstance(other, Mapping) and len(other) != self._n:
            return False  # before `Mapping` makes a dict of every node
        return super().__eq__(other)


def check_not_masked(array, name):
    """NumPy would use what is under a mask, and pyarrow may give another item for a null.

    Arrays of pyarrow and polars have `is_null`.
    """
    if np.ma.is_masked(array) or (hasattr(array, "is_null") and np.asarray(array.is_null()).any()):
        raise ValueError(f"{name} has masked entries or nulls. Drop those rows, or fill them in")


def python_items(labels):
    """`labels` to iterate over: an array of pyarrow's would give scalars that equal no label."""
    return labels.to_pylist() if hasattr(labels, "to_pylist") else labels


def label_array(labels, name):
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
    check_not_masked(labels, name)
    if hasattr(labels, "__array__"):  # also a pandas Series, whose items are slow to iterate over
        array = np.asarray(labels)
        kind = array.dtype.kind
        if kind not in "mM":  # for dates, the items as they are
            # A copy, in the byte order of this machine, as pandas takes no other
            return array.astype(array.dtype.newbyteorder("=") if kind in "iu" else object)
    labels = list(python_items(labels))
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
    id_to_key = label_array(id_to_key, "id_to_key").tolist()
    key_to_id = Labels(zip(id_to_key, range(n), strict=True))
    if len(key_to_id) != n:
        twice = next(key for i, key in enumerate(id_to_key) if key_to_id[key] != i)
        raise ValueError(f"The label {twice!r} is given to more than one node")
    return key_to_id, id_to_key


def is_missing(label):
    try:
        if label != label:  # noqa: PLR0124 (NaN is not equal to itself)
            return True
    except TypeError:  # pandas.NA cannot say
        return True
    return label is None


def number_labels(labels):
    """The number of each label, and the labels in order: numbered as they first appear."""
    if sys.modules.get("pandas") is not None:
        import pandas as pd  # which waits if another thread is still importing it

        # Faster than a dict: twice for strings, and 20 times for integers
        ids, unique = pd.factorize(labels)  # the number of a missing label is -1
        names = unique.tolist()
        if labels.dtype.kind not in "OSU":
            return ids, names
        # Before 3.1, pandas reads a string up to the first "\0", so two names can get one number.
        # A long name with a lone surrogate can get two.
        given = ids >= 0
        if (unique[ids[given]] == labels[given]).all() and len(set(names)) == len(names):
            return ids, names
    key_to_id = defaultdict(count().__next__)
    ids = np.fromiter(map(key_to_id.__getitem__, labels.tolist()), np.int64, len(labels))
    unique = list(key_to_id)
    if labels.dtype == object and any(missing := [is_missing(label) for label in unique]):
        ids[np.isin(ids, np.flatnonzero(missing))] = -1
    return ids, unique


def ids_of(key_to_id, nodes):
    """The id of each of `nodes`. Raises TypeError if `nodes` is a node itself."""
    if output_type(nodes) is Vector:
        if nodes.size != (n := len(key_to_id)):
            raise ValueError(f"The Vector has size {nodes.size}, but the graph has {n} nodes")
        if nodes.dtype == dtypes.BOOL:
            nodes = select.valuene(nodes, False).new()
        return nodes.to_coo(values=False)[0]
    check_many(key_to_id, nodes)
    check_not_masked(nodes, "nodes")
    if isinstance(nodes, np.ndarray) and nodes.ndim == 1 and nodes.dtype.kind in "iuU":
        are_ids = isinstance(key_to_id, IdLabels) and nodes.dtype.kind != "U"
        if are_ids and (nodes.size == 0 or (nodes.min() >= 0 and nodes.max() < len(key_to_id))):
            return nodes.astype(np.uint64)
        nodes = nodes.tolist()  # a dict finds Python's numbers and strings faster than NumPy's
    nodes = python_items(nodes)
    if isinstance(key_to_id, IdLabels):
        nodes = list(nodes)
        ids = key_to_id.ids_of(nodes)
        if ids is not None and len(ids) == len(nodes):
            return ids
    return np.fromiter(map(key_to_id.__getitem__, nodes), np.uint64)


def vector_from_ids(ids, values=True, dtype=None, *, size, name=None):
    """`Vector.from_coo`, for ids that may not ascend.

    SuiteSparse:GraphBLAS sorts them only if it finds an id that is too small or a repeat, and each
    thread looks at a slice of the ids. For the id before its slice, versions 10.0 to 10.5 look
    where another thread may not have written yet. So they can miss what is wrong only at the start
    of a slice, and then values are at the wrong ids. Two sorted lists of the same length, one after
    the other, are such ids. What is wrong inside of a slice they always find, so this puts the
    first two out of order.

    This can be `Vector.from_coo` again when the oldest python-graphblas we allow has the repair.
    """
    ids = np.asarray(ids, np.uint64)
    if not (ids[1:] > ids[:-1]).all() and ids[0] <= ids[1]:
        if np.ndim(values) == 0:  # an id may be there twice
            ids = np.concatenate([[ids.max(), ids.min()], ids])
        else:
            # As `from_coo` makes an array of them; their type can depend on how that is done
            values, dtype = values_to_numpy_buffer(values, dtype, copy=True, subarray_after=1)
            ids = ids.copy()
            ids[:2], values[:2] = ids[1::-1], values[1::-1]
    return Vector.from_coo(ids, values, dtype, size=size, name=name)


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
