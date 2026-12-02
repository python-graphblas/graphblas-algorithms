from collections.abc import Mapping
from itertools import islice

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, binary, dtypes, unary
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
    return rv


def note_values(G, graph, weight):
    """Note in `G`'s cache what a name that yields `weight`'s values needs from `graph`.

    For `G` converted from the NetworkX `graph`, one pass over its edges notes two things.
    Which edges lack `weight` (`missing`): the conversion gives them 1, as NetworkX reads a
    missing weight, where such a name gives them its default. And why a value present would
    not come back from `G`'s matrix as it was given (`unexact`), if one would not.
    """
    key_to_id = G._key_to_id
    rows = []
    cols = []
    values = []
    for u, nbrs in graph._adj.items():
        for v, datadict in nbrs.items():
            if weight in datadict:
                values.append(datadict[weight])
            else:
                rows.append(key_to_id[u])
                cols.append(key_to_id[v])
    if rows:
        n = len(key_to_id)
        G._cache["missing", weight] = Matrix.from_coo(
            rows, cols, True, nrows=n, ncols=n, dtype=dtypes.BOOL
        )
    if (reason := _changed_values(values, G._A.dtype)) is not None:
        G._cache["unexact", weight] = reason


def note_unchecked(G, weight, name):
    """Note that `G`, converted for `name`, has neither of `note_values`' notes for `weight`."""
    G._cache["unexact", weight] = f"was converted for {name}, which did not check its values"


def missing(G, weight):
    """The edges of `G` whose `weight` was missing (from `note_values`), or None."""
    return G._cache.get(("missing", weight))


def unexact(G, weight):
    """Why `G`'s values of `weight` may not be those it was given, or None if they are.

    From `note_values` or `note_unchecked`. A graph built otherwise, as by a caller who holds
    its values already, is read as it is.
    """
    return G._cache.get(("unexact", weight))


def _changed_values(values, dtype):
    """Why a matrix of `dtype` built from `values` would not give each back as it is, or None.

    It may change an int: one past 2**53 in a float or complex matrix (2**53 + 1 beside a float
    comes back as 9007199254740992.0), and one outside int64 (2**63 comes back as a float, or
    as a uint64). Either is refused, whether or not it rounds. A value of a type GraphBLAS has
    no type for (a numpy time, a long double, or anything not a number) is refused too.
    A change of type alone is not: 3 beside a float comes back as 3.0, and True as 1 or 1.0.
    """
    # numpy gives a long double its own type even where it is a double
    foreign = (
        np.timedelta64,
        np.datetime64,
        *({np.longdouble, np.clongdouble} - {np.float64, np.complex128}),
    )
    int_kinds = []
    for kind in set(map(type, values)):
        if issubclass(kind, foreign):
            return f"has a value of type {kind.__name__}, which GraphBLAS has no type for"
        if issubclass(kind, int | np.integer):  # bool subclasses int
            int_kinds.append(kind)
        elif not issubclass(kind, float | complex | np.number | np.bool_):
            return f"has a value of type {kind.__name__}, which a GraphBLAS matrix does not hold"
    if not int_kinds:
        return None
    ints = [int(value) for value in values if isinstance(value, tuple(int_kinds))]
    lo = min(ints)
    hi = max(ints)
    if lo < -(2**63) or hi >= 2**63:
        return f"has an int outside int64, which its {dtype.name} matrix may not give back as it is"
    if dtype.np_type.kind in "fc" and max(-lo, hi) > 2**53:
        return f"has an int past 2**53, which its {dtype.name} matrix may not give back as it is"
    return None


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
    return self._get_property[self._cache_aliases.get(name, name)](self, mask)


def get_properties(self, names, *, mask=None):
    if isinstance(names, str):
        # Separated by commas and/or spaces
        names = [
            self._cache_aliases.get(name, name)
            for name in names.replace(" ", ",").split(",")
            if name
        ]
    else:
        names = [self._cache_aliases.get(name, name) for name in names]
    results = {
        name: self._get_property[name](self, mask)
        for name in sorted(names, key=self._property_priority.__getitem__)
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
    if key not in self._cache:
        self._cache[key] = func(*args, **kwargs)
    return self._cache[key]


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
