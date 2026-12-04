from collections.abc import Mapping
from itertools import islice

import graphblas as gb
import numpy as np
from graphblas import Matrix, Scalar, Vector, binary, dtypes, unary
from graphblas.core import ffi, lib
from graphblas.core.matrix import TransposedMatrix


class _Preserve:
    """The value of `weight` that means "whatever values this graph already carries".

    Also `to_networkx`'s default `edge_attribute`: the name those values were read from.
    """

    __slots__ = ()

    def __repr__(self):
        return "PRESERVE"


PRESERVE = _Preserve()


def _structure_of(G):
    """`G` with its values replaced by integer ones, and a cache of its own.

    The matrix is the one a conversion with no weight builds, dtype included. The fresh cache
    matters as much: a weighted graph's cached properties (and answers a wrapper cached with
    `_cacheit`) were computed from its values.
    """
    A = G._A.apply(unary.one).new(dtype=dtypes.INT64, name="structure")
    rv = type(G)(A, key_to_id=G._key_to_id)
    rv.graph.update(G.graph)
    return rv


def _has_no_values_to_drop(G):
    """Whether `G` has no entries, or holds integer ones as a conversion with no weight builds."""
    A = G._A
    if not A.nvals:
        return True
    if A.dtype != dtypes.INT64:
        return False
    value = G.get_property("iso_value")
    return value is not None and value.value == 1


def drop_unrequested_values(G, weight):
    """`G` as a call that asked for `weight` may see it: its values only if `weight` names them.

    A graph holds one set of values and the name of the attribute they came from (`G._weight`,
    None when nothing named them, as for a graph built from a Matrix without `weight=`). A call
    reads them only when its `weight` is that name; every other call gets weights of 1, as
    NetworkX reads a missing attribute. NetworkX's conversion cache is one way a graph with
    other values arrives: it serves a conversion to a later call that asks for less. `PRESERVE`
    is for the wrappers that rebuild their input and so want whatever values it holds.
    """
    if weight is PRESERVE or (weight is not None and weight == G._weight):
        return G
    if _has_no_values_to_drop(G):
        return G  # the usual unweighted conversion is not copied
    return G._cacheit("structure", _structure_of, G)


################
# Classmethods #
################


def from_networkx(cls, G, weight=None, dtype=None):
    if weight is PRESERVE:
        # Reached only by a direct call: through the dispatcher the graph is already converted.
        # So the graph is read, and refused, as the dispatcher reads one it is asked to preserve.
        from ..interface import _unrebuildable

        weight, reason = _unrebuildable(G, None, preserve_edge_attrs=True)
        if reason is not None:
            raise NotImplementedError(reason)
    rv = cls()
    rv._key_to_id = {k: i for i, k in enumerate(G)}
    if rv._key_to_id:
        rv._A = gb.io.from_networkx(G, nodelist=rv._key_to_id, weight=weight, dtype=dtype)
    else:
        rv._A = Matrix(dtype if dtype is not None else float)
    rv._weight = weight
    rv.clear_cache()
    return rv


##############
# Properties #
##############


def id_to_key(self):
    if self._id_to_key is None:
        self._id_to_key = {val: key for key, val in self._key_to_id.items()}
    return self._id_to_key


###########
# Methods #
###########


def get_property(self, name, *, mask=None):
    return self._get_property[self._cache_aliases.get(name, name)](current_snapshot(self), mask)


def get_properties(self, names, *, mask=None):
    return _get_properties(self, None, names, mask)


def _get_properties(G, snapshot, names, mask):
    # `G` is the graph or its class: the property tables. A graph's own call takes its current
    # snapshot; a getter's call (through `_Snapshot.get_properties`) stays on its own.
    if isinstance(names, str):
        # Separated by commas and/or spaces
        names = [
            G._cache_aliases.get(name, name) for name in names.replace(" ", ",").split(",") if name
        ]
    else:
        names = [G._cache_aliases.get(name, name) for name in names]
    if snapshot is None:
        snapshot = current_snapshot(G)
    results = {
        name: G._get_property[name](snapshot, mask)
        for name in sorted(names, key=G._property_priority.__getitem__)
    }
    return [results[name] for name in names]


def dict_to_vector(self, d, *, size=None, dtype=None, name=None):
    if d is None:
        return None
    if size is None:
        size = len(self)
    key_to_id = self._key_to_id
    indices, values = zip(*((key_to_id[key], val) for key, val in d.items()), strict=True)
    return Vector.from_coo(indices, values, size=size, dtype=dtype, name=name)


def list_to_vector(self, nodes, dtype=None, *, values=True, size=None, name=None):
    if nodes is None:
        return None
    if size is None:
        size = len(self)
    key_to_id = self._key_to_id
    index = [key_to_id[key] for key in nodes]
    return Vector.from_coo(index, values, size=size, dtype=dtype, name=name)


def list_to_mask(self, nodes, *, size=None, name="mask"):
    if nodes is None:
        return None
    return self.list_to_vector(nodes, size=size, name=name).S


def list_to_ids(self, nodes):
    if nodes is None:
        return None
    key_to_id = self._key_to_id
    return np.fromiter((key_to_id[key] for key in nodes), np.uint64)


def list_to_keys(self, indices):
    if indices is None:
        return None
    id_to_key = self.id_to_key
    return [id_to_key[idx] for idx in indices]


def set_to_vector(self, nodes, dtype=bool, *, ignore_extra=False, size=None, name=None):
    if nodes is None:
        return None
    if size is None:
        size = len(self)
    key_to_id = self._key_to_id
    if ignore_extra:
        if not isinstance(nodes, set):
            nodes = set(nodes)
        nodes = nodes & key_to_id.keys()
    index = [key_to_id[key] for key in nodes]
    return Vector.from_coo(index, True, size=size, dtype=dtype, name=name)


def vector_to_dict(self, v, *, mask=None, fill_value=None):
    if mask is not None:
        if fill_value is not None and v.nvals < mask.parent.nvals:
            v(mask, binary.first) << fill_value
    elif fill_value is not None and v.nvals < v.size:
        v(mask=~v.S) << fill_value
    id_to_key = self.id_to_key
    # Python scalars, as `vector_to_list` gives: NetworkX rejects a numpy scalar in a result.
    indices, values = v.to_coo(sort=False)
    return {
        id_to_key[index]: value
        for index, value in zip(indices.tolist(), values.tolist(), strict=True)
    }


def vector_to_list(self, v, *, values_are_keys=False):
    id_to_key = self.id_to_key
    return [
        id_to_key[idx]
        for idx in v.to_coo(indices=not values_are_keys, values=values_are_keys, sort=True)[
            bool(values_are_keys)
        ].tolist()
    ]


def vector_to_nodemap(self, v, *, mask=None, fill_value=None, values_are_keys=False):
    from .nodemap import NodeMap

    if mask is not None:
        if fill_value is not None and v.nvals < mask.parent.nvals:
            v(mask, binary.first) << fill_value
        fill_value = None

    rv = NodeMap(
        v, fill_value=fill_value, values_are_keys=values_are_keys, key_to_id=self._key_to_id
    )
    rv._id_to_key = self._id_to_key
    return rv


def vector_to_nodeset(self, v):
    from .nodeset import NodeSet

    rv = NodeSet(v, key_to_id=self._key_to_id)
    rv._id_to_key = self._id_to_key
    return rv


def vector_to_set(self, v):
    id_to_key = self.id_to_key
    indices, _ = v.to_coo(values=False, sort=False)
    return {id_to_key[index] for index in indices}


def matrix_to_nodenodemap(self, A, *, fill_value=None, values_are_keys=False):
    from .nodemap import NodeNodeMap

    rv = NodeNodeMap(
        A, fill_value=fill_value, values_are_keys=values_are_keys, key_to_id=self._key_to_id
    )
    rv._id_to_key = self._id_to_key
    return rv


def matrix_to_vectornodemap(self, A):
    from .nodemap import VectorNodeMap

    rv = VectorNodeMap(A, key_to_id=self._key_to_id)
    rv._id_to_key = self._id_to_key
    return rv


def matrix_to_dicts(self, A, *, use_row_index=False, use_column_index=False, values_are_keys=False):
    """Convert a Matrix to a dict of dicts of the form ``{row: {col: val}}``

    Use ``use_row_index=True`` to return the row index as keys in the dict,
    and likewise for `use_column_index=True``.

    """
    if isinstance(A, TransposedMatrix):
        # Not covered
        d = A.T.ss.export("hypercsc")
        rows = d["cols"].tolist()
        col_indices = d["row_indices"].tolist()
        use_row_index, use_column_index = use_column_index, use_row_index
    else:
        d = A.ss.export("hypercsr")
        rows = d["rows"].tolist()
        col_indices = d["col_indices"].tolist()
    indptr = d["indptr"]
    values = d["values"]
    if d["is_iso"]:
        values = np.broadcast_to(values, len(col_indices))  # an iso export holds one value
    values = values.tolist()
    id_to_key = self.id_to_key
    if values_are_keys:
        values = [id_to_key[val] for val in values]
    # Not a sliding window over `indptr`: a matrix with no entries has a one-element `indptr`.
    it = zip(rows, indptr[:-1].tolist(), indptr[1:].tolist(), strict=True)
    if use_row_index and use_column_index:
        return {
            row: dict(zip(col_indices[start:stop], values[start:stop], strict=True))
            for row, start, stop in it
        }
    if use_row_index:
        return {
            row: {
                id_to_key[col]: val
                for col, val in zip(col_indices[start:stop], values[start:stop], strict=True)
            }
            for row, start, stop in it
        }
    if use_column_index:
        return {
            id_to_key[row]: dict(zip(col_indices[start:stop], values[start:stop], strict=True))
            for row, start, stop in it
        }
    return {
        id_to_key[row]: {
            id_to_key[col]: val
            for col, val in zip(col_indices[start:stop], values[start:stop], strict=True)
        }
        for row, start, stop in it
    }


def to_networkx(self, edge_attribute=PRESERVE):
    """Materialize as a NetworkX graph.

    The values are written under `edge_attribute`, by default the attribute they were read
    from. With None, or by default for an unweighted graph, the edges carry no data.
    """
    import networkx as nx

    if edge_attribute is PRESERVE:
        edge_attribute = self._weight
    if self.is_directed():
        G = nx.DiGraph()
        A = self._A
    else:
        G = nx.Graph()
        A = self.get_property("L+")
    G.add_nodes_from(self._key_to_id)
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


def _cacheit(self, key, func, *args, **kwargs):
    snapshot = current_snapshot(self)
    cache = snapshot._properties
    if key in cache:
        return cache[key]
    value = func(*args, **kwargs)
    # `func` reads the graph itself, so its value is kept only if the matrix is still the one
    # stamped (one replaced and then put back during `func` is not seen)
    if current_snapshot(self) is snapshot:
        cache[key] = value
    return value


#########
# Cache #
#########
# A graph's cache is one `_Snapshot`: its matrix, read once, that matrix's GraphBLAS handle and
# number of entries (the stamp), and the properties computed from it. `get_property`,
# `get_properties`, `_cacheit`, `_cache` and `cache_info` take the graph's current snapshot,
# making a new one when `_A` was replaced or gained or lost entries, and put it in place with one
# store. A getter is given the snapshot in place of the graph: it reads `_A` and `_properties`
# from it and asks it for the properties it needs, so a value lands only in the dict of the
# matrix it was computed from, whatever other threads do to the graph meanwhile. A snapshot
# another thread has replaced serves its call to the end and is then dropped. Code that reads
# the matrix and caches from it outside a getter (`checked_sum_type`, `is_acyclic`) takes one
# snapshot with `current_snapshot` and reads both from it.
#
# Readers that share a snapshot fill one dict, and each store can give the GIL to another
# thread, so a reader can find any part of what another call stores. A getter reads only keys
# it has found or stored itself, never one it leaves to a nested call to store.
#
# The snapshot holds the matrix, so its handle is not freed and given to another matrix while it
# is compared; a handle keeps its dtype for its life. The count is read by one C call into a
# buffer the snapshot holds, half the cost of `A._nvals` and a sixth of `A.nvals`; threads
# sharing a snapshot write the same matrix's count into it.

_MISSING = object()


class _PropertyCache(dict):
    """A graph's cached properties.

    A GraphBLAS value is finished (`wait`) as it is stored, so that threads sharing the graph
    only ever read it. The getters store a value again on every call (filling one key from
    another); a value the key already holds is left as it is, without a second `wait`.
    """

    __slots__ = ()

    def __setitem__(self, key, value):
        if dict.get(self, key, _MISSING) is value:
            return
        if isinstance(value, (Matrix, Vector, Scalar)):
            value.wait()  # a cached graph (`structure`) finished its matrix as it was made
        dict.__setitem__(self, key, value)


class _Snapshot:
    """A graph's matrix as one stamp saw it, with the properties computed from that matrix."""

    __slots__ = ("_A", "_buffer", "_graph_type", "_handle", "_nvals", "_properties")

    def __init__(self, graph_type, A):
        # Once per stamp: an unfinished matrix is written to by the reads of later checks
        A.wait()
        self._A = A
        self._handle = A.gb_obj[0]
        self._nvals = A._nvals
        self._buffer = ffi.new("GrB_Index*")
        self._properties = _PropertyCache()
        self._graph_type = graph_type

    def get_property(self, name, *, mask=None):
        G = self._graph_type
        return G._get_property[G._cache_aliases.get(name, name)](self, mask)

    def get_properties(self, names, *, mask=None):
        return _get_properties(self._graph_type, self, names, mask)


_matrix_nvals = lib.GrB_Matrix_nvals


def current_snapshot(self):
    """The graph's snapshot, made anew if `_A` was replaced or gained or lost entries."""
    snapshot = self._snapshot
    A = self._A
    handle = A.gb_obj[0]
    # A failed call (a freed handle) makes a new snapshot too, whose `_nvals` raises the error
    if (
        snapshot._handle != handle
        or _matrix_nvals(snapshot._buffer, handle)
        or snapshot._buffer[0] != snapshot._nvals
    ):
        snapshot = self._snapshot = _Snapshot(type(self), A)
    return snapshot


def cache(self):
    return current_snapshot(self)._properties


def clear_cache(self):
    """Forget the cached properties; the next call computes what it needs again.

    This happens by itself when the matrix is replaced or gains or loses entries. Call it after
    a change that keeps the number of entries: new values, `A << B` with as many entries, one
    entry added and another removed, a resize.
    """
    self._snapshot = _Snapshot(type(self), self._A)


def cache_info(self):
    """The bytes each cached property holds, by key.

    GraphBLAS objects and numpy arrays are counted. Memory counted already (the matrix itself,
    or a value stored under two keys) counts 0, and a cached graph counts its matrix and its
    own cache.
    """
    snapshot = current_snapshot(self)
    seen = {id(snapshot._A)}
    # a copy of the items: a reader sharing the graph may store a property meanwhile
    return {key: _nbytes(value, seen) for key, value in list(snapshot._properties.items())}


def _nbytes(value, seen):
    if id(value) in seen:
        return 0
    if isinstance(value, (tuple, list)):
        return sum(_nbytes(item, seen) for item in value)
    seen.add(id(value))
    if isinstance(value, (Matrix, Vector)):
        return value.ss.nbytes
    if isinstance(value, Scalar):  # what GraphBLAS holds, as `ss.nbytes` counts it
        return value.__sizeof__() - object.__sizeof__(value)
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(getattr(value, "_A", None), Matrix):
        items = list(value._cache.values())
        return _nbytes(value._A, seen) + sum(_nbytes(item, seen) for item in items)
    return 0


def getstate(self):
    # A snapshot's handle and buffer do not pickle: a copy carries its matrix and properties,
    # both from one snapshot, and is stamped afresh in `setstate`
    snapshot = current_snapshot(self)
    state = self.__dict__.copy()
    state["_A"] = snapshot._A
    state["_snapshot"] = dict(snapshot._properties)
    return state


def setstate(self, state):
    state = dict(state)
    # A graph pickled before snapshots, by any earlier release, holds its properties in `_cache`
    properties = state.pop("_snapshot", None) or state.pop("_cache", {})
    self.__dict__.update(state)
    self.clear_cache()
    cache = self._snapshot._properties
    for key, value in properties.items():
        cache[key] = value


def renumber_key_to_id(self, indices):
    """Create `key_to_id` for e.g. a subgraph with node ids from `indices`"""
    id_to_key = self.id_to_key
    return {id_to_key[index]: i for i, index in enumerate(indices)}
    # Alternative (about the same performance)
    # keys = self.list_to_keys(indices)
    # return dict(zip(keys, range(len(indices)), strict=True))


#########
# Reprs #
#########

# A map prints as the dict NetworkX would return, and a NodeSet in set notation, unless it holds
# more than this many entries, as a result over every node of a large graph does; then it prints
# the first few entries at each level and "...", as numpy summarizes an array past 1000 elements.
_REPR_THRESHOLD = 1000
_REPR_EDGEITEMS = 3


def dict_repr(m, entries, summarize=None):
    """`m` as its dict would print; `entries` counts the entries of nested maps too."""
    if summarize is None:
        summarize = entries > _REPR_THRESHOLD
    items, more = m.items(), ""
    if summarize and len(m) > _REPR_EDGEITEMS:
        items, more = islice(items, _REPR_EDGEITEMS), ", ..."
    parts = [
        f"{key!r}: {dict_repr(val, len(val), summarize) if isinstance(val, Mapping) else repr(val)}"
        for key, val in items
    ]
    return "{" + ", ".join(parts) + more + "}"


def set_repr(s):
    """`s` in set notation, in node order."""
    if not s:
        return "set()"
    keys, more = iter(s), ""
    if len(s) > _REPR_THRESHOLD:
        keys, more = islice(keys, _REPR_EDGEITEMS), ", ..."
    return "{" + ", ".join(map(repr, keys)) + more + "}"
