from collections.abc import Iterable
from contextlib import suppress
from copy import deepcopy
from itertools import pairwise

import graphblas as gb
import numpy as np
from graphblas import Matrix, Scalar, Vector, monoid, select
from graphblas.core.utils import output_type
from graphblas.dtypes import lookup_dtype

import graphblas_algorithms as ga

from . import _build, _networkx
from ._adjacency import Adjacency, Nodes
from ._labels import (
    IdLabels,
    Labels,
    check_not_masked,
    check_pairs,
    has_label,
    ids_of,
    label_rows,
    python_items,
    vector_from_ids,
)
from ._networkx import import_networkx
from ._properties import ALIASES, compute_property, rowwise
from ._values import AUTO, as_integers, as_stored, check_symmetric, edge_values

# The methods of a NetworkX graph that change it
_CHANGES = {
    "add_edge",
    "add_edges_from",
    "add_node",
    "add_nodes_from",
    "add_weighted_edges_from",
    "clear",
    "clear_edges",
    "remove_edge",
    "remove_edges_from",
    "remove_node",
    "remove_nodes_from",
    "update",
}


def _from_networkx(name):
    """A method of NetworkX's graph classes that needs only what `Graph` defines."""

    def method(self, *args, **kwargs):
        nx = import_networkx(name)
        cls = nx.DiGraph if self.is_directed() else nx.Graph
        return getattr(cls, name)(self, *args, **kwargs)

    method.__name__ = name
    return method


def _way_in(cls, data):
    """What to do with `data`, which is no Matrix, to make a `cls` of it."""
    kind = type(data)
    package = kind.__module__.partition(".")[0]
    if isinstance(data, Graph):
        return "this is a graph already, whose Matrix is `G.matrix`"
    if kind.__name__ == "TransposedMatrix":
        return "use `.new()` to make one of a TransposedMatrix"
    if package == "networkx":
        if hasattr(data, "is_directed") and data.is_directed():
            cls = ga.DiGraph
        return f"use `ga.{cls.__name__}.from_networkx` for a NetworkX graph"
    if package == "pandas":
        way = f"use `ga.{cls.__name__}.from_edges` for the columns of a {kind.__name__}"
        if hasattr(data, "columns"):
            way += ", or `from_dense` if it has a row and a column for each node"
        return way
    if package == "scipy":
        return "use `graphblas.io.from_scipy_sparse` to make one of a SciPy array"
    if package == "numpy":
        return (
            f"use `ga.{cls.__name__}.from_dense` for an array with a row and a column for each "
            "node, or `from_edges(a[:, 0], a[:, 1])` for one with a row for each edge"
        )
    make = f"ga.{cls.__name__}.from_edges"
    return (
        f"got {kind.__name__}. Use `{make}(source, target)`, or `{make}(*zip(*pairs))` for a list "
        "of pairs. If the nodes are row numbers, `from_coo` is faster"
    )


def _check_lists(G, *args):
    """Refuse one name in place of a list. A string would be read letter by letter."""
    for nodes in args:
        is_one = isinstance(nodes, str) or has_label(G._key_to_id, nodes)
        if is_one or not isinstance(nodes, Iterable):
            hint = f"For one node, give [{nodes!r}]"
            raise TypeError(f"Expected a list of nodes; got {nodes!r}. {hint}")


def _set_by_a_view(self, _value):
    """Do nothing: by now, the setter of `_node` has made the whole graph."""
    if not getattr(self, "frozen", False):
        raise AttributeError("The edges of this graph are `G.matrix`")


def _finish(value):
    """Have SuiteSparse:GraphBLAS do now what it would leave for the first read of `value`.

    It may leave rows unsorted, new entries unmerged and a hypersparse matrix without its index,
    and whoever reads first writes them. Threads that do that at once crash or spoil the matrix, so
    the user guide asks for `wait` first. This runs before a second thread can see `value`.
    """
    if isinstance(value, (Matrix, Vector, Scalar)):
        value.wait()
    elif isinstance(value, tuple):
        for item in value:
            _finish(item)


def _by_node(others, places, values, nodes, names=None):
    """A copy of the dict `others` with `values` at the `nodes` in these `places`, in order.

    With `names`, a value is a place in them, and gives the name there.
    """
    values = values.tolist()  # Python's numbers, as `json` refuses NumPy's
    if names is not None:
        values = [names[value] for value in values]
    if len(places) == len(nodes):
        return dict(zip(nodes, values, strict=True))
    rv = others.copy()
    rv.update(zip(map(nodes.__getitem__, places.tolist()), values, strict=True))
    return rv


def _check_size(self, v):
    """Refuse what is not a Vector, or is one of another graph, whose labels are not these."""
    if (kind := output_type(v)) is not Vector:
        hint = ". Take one row of it, as in `S[i, :]`" if kind is Matrix else ""
        raise TypeError(f"Expected a Vector; got {kind.__name__}{hint}")
    if v.size != len(self):
        raise ValueError(f"The Vector has size {v.size}, and the graph has {len(self)} nodes")


class Graph:
    """A graph whose edges are a GraphBLAS Matrix, for this package's and NetworkX's functions.

    To draw it, pass `G.to_networkx()`: NetworkX's layouts take a graph that is not a `nx.Graph`
    as a list of nodes, and leave out its edges without a word.
    """

    __networkx_backend__ = "graphblas"

    def __init__(
        self,
        incoming_graph_data=None,
        *,
        key_to_id=None,
        id_to_key=None,
        weight=AUTO,
        assume_symmetric=False,
        **attr,
    ):
        """Wrap a square adjacency Matrix: `A[i, j]` is the edge i -> j.

        If its values are weights, the graph holds the Matrix itself, not a copy. If not, it may
        hold another, and then a later change to yours does not reach the graph.

        The Matrix of an undirected graph must be symmetric, up to rounding if its values are
        weights. This is checked once, in about the time it takes to transpose it;
        `assume_symmetric=True` skips the check, and then a Matrix that is not symmetric gives
        wrong answers. `from_coo` and `from_edges` take each edge in one direction.

        `id_to_key` lists the nodes' labels in row order, and `key_to_id` maps each label to its
        row; give either. With neither, a node's label is its row number. The nodes of the graph are
        in the order of the rows, whatever the order of `key_to_id`.

        What is computed from `G.matrix` is kept for later calls, so call `clear_cache` after
        changing its entries. Do not change its size.

        `weight` names the edge attribute the values are. A call that asks for that attribute
        reads them, and any other call reads 1 for every edge. By default the values are the
        attribute "weight". With `weight=None`, or by default for a BOOL Matrix, the Matrix only
        says which edges exist, and the graph holds one with the integer 1 for each. A BOOL Matrix
        whose values are named is copied, as 0 and 1.
        """
        if incoming_graph_data is None:
            A = Matrix()
        else:
            try:
                # Does not copy if A is a Matrix!
                A = gb.core.utils.ensure_type(incoming_graph_data, Matrix)
            except TypeError:
                raise TypeError(
                    f"ga.{type(self).__name__} wraps a graphblas.Matrix; "
                    + _way_in(type(self), incoming_graph_data)
                ) from None
            if A.nrows != A.ncols:
                raise ValueError(f"Adjacency matrix must be square; got {A.nrows} x {A.ncols}")
        A, weight = edge_values(A, weight)
        if not assume_symmetric and not self.is_directed():
            check_symmetric(A, values=weight is not None)
        self._set(A, weight, *label_rows(A.nrows, key_to_id, id_to_key))
        self.graph.update(attr)

    def _set(self, A, weight, key_to_id, id_to_key):
        self.graph = {}  # the attributes of the graph, as in NetworkX
        A.wait()  # see `_finish`
        self._A = A
        self._weight = weight
        self._key_to_id = Labels(key_to_id) if type(key_to_id) is dict else key_to_id
        self._id_to_key = id_to_key
        self._node_attrs = {}  # {attribute: {node: value}}
        self._cache = {}

    # Graphblas-specific methods
    @classmethod
    def _of(cls, A, weight, key_to_id=None):
        """A graph of parts that are known to fit together, for this package's own use."""
        rv = cls.__new__(cls)
        A, weight = edge_values(A, weight)
        rv._set(A, weight, IdLabels(A.nrows) if key_to_id is None else key_to_id, None)
        return rv

    def __getattr__(self, name):  # called for what the class does not have
        if name in _CHANGES:
            raise AttributeError(
                f"The nodes and edges of a ga.{type(self).__name__} cannot be changed, so it has "
                f"no `{name}`. Build one with `from_edges`, which takes nodes without edges too, "
                "or get a new one, in little time, from this one's `with_edges`, `without_edges` "
                "or `without_nodes`, or from `ga.compose`."
            )
        return object.__getattribute__(self, name)  # the usual error

    def __getstate__(self):
        # The cache can be computed again, and may be several times the size of the graph.
        return self.__dict__ | {"_cache": {}}

    def __setstate__(self, state):
        # An older pickle may lack the first two, hold values that are no weights, and have its
        # labels out of row order.
        self.__dict__.update({"_weight": "weight", "_node_attrs": {}} | state)
        self._A, self._weight = edge_values(self._A, self._weight)
        self._A.wait()  # see `_finish`
        self._key_to_id, _ = label_rows(self._A.nrows, self._key_to_id, None)

    def __str__(self):
        named = f" named {self.name!r}" if self.name else ""
        nodes, edges = self.number_of_nodes(), self.number_of_edges()
        return f"{type(self).__name__}{named} with {nodes} nodes and {edges} edges"

    def clear_cache(self):
        """Forget what was computed from `G.matrix`, as after changing its entries."""
        self._A.wait()  # see `_finish`
        self._cache = {}

    from_networkx = classmethod(_networkx.from_networkx)
    from_coo = classmethod(_build.from_coo)
    from_edges = classmethod(_build.from_edges)
    from_dense = classmethod(_build.from_dense)
    to_networkx = _networkx.to_networkx

    @property
    def id_to_key(self):
        """The label of each row, in a sequence."""
        if self._id_to_key is None:
            if isinstance(self._key_to_id, IdLabels):
                self._id_to_key = range(len(self._key_to_id))
            else:
                self._id_to_key = list(self._key_to_id)
        return self._id_to_key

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
        """A Vector of the values of `d`, a dict by node.

        A key that is not a node is left out without an error, as `d` may know more than the graph.
        `dtype` is the type of the values, by default the one that NumPy gives them, or uint64 for
        integers of 2**63 and more beside smaller ones.
        """
        if d is None:
            return None
        key_to_id = self._key_to_id
        # NetworkX looks up each node, and so does not notice other keys
        items = {key_to_id[key]: val for key, val in d.items() if key in key_to_id}
        ids, values = np.fromiter(items, np.uint64), list(items.values())
        if dtype is None:
            values = as_integers(np.array(values), values)
        else:
            values = np.fromiter(values, lookup_dtype(dtype).np_type)
        return vector_from_ids(ids, values, dtype, size=len(self), name=name)

    def list_to_vector(self, nodes, *, values=True):
        """A Vector with True at each of `nodes`: a list of labels, or a Vector.

        In a Vector of bools, False means that the node is not one of them. `values` is another
        value for all of them, or a list with one for each. A label that is not a node raises
        KeyError.
        """
        if nodes is None:
            return None
        if isinstance(values, Iterable):
            check_pairs(nodes=nodes, values=values)
            if isinstance(values, (list, tuple)):
                values = as_integers(np.array(values), values)
            elif hasattr(values, "__array__"):
                check_not_masked(values, "values")
                values = as_stored(np.asarray(values))
        return vector_from_ids(self.list_to_ids(nodes), values, size=len(self))

    def list_to_mask(self, nodes):
        """The mask of `nodes`, `list_to_vector(nodes).S`, to write only there."""
        return None if nodes is None else self.list_to_vector(nodes).S

    def list_to_ids(self, nodes):
        """The row number of each of `nodes`: a list of labels, or a Vector.

        A Vector stands for the nodes that it has an entry for, but False means not in the set. This
        is how algorithms return sets.
        """
        return None if nodes is None else ids_of(self._key_to_id, nodes)

    def keys_by_id(self):
        """The nodes in an object array, each at its id: `keys[ids]` is faster than a dict."""
        return self._cacheit("keys_by_id", lambda: np.fromiter(self, object, len(self)))

    def to_edges(self):
        """The edges in three arrays, `source, target, values`, as `from_edges` takes them.

        The first two hold labels. An undirected edge is there once, as `source` the node that comes
        first in `list(G)`. `values` is None for a graph without weights. The arrays leave out the
        nodes without edges, so to make the same graph again, use
        `from_edges(*G.to_edges(), nodes=list(G))`.

        For row numbers in place of labels, use `G.matrix.to_coo()`.
        """
        A = self._A if self.is_directed() else self.get_property("U+")
        rows, cols, values = rowwise(A).to_coo(values=self._weight is not None)
        if isinstance(self._key_to_id, IdLabels):
            return rows.astype(np.int64), cols.astype(np.int64), values
        keys = self.keys_by_id()
        if set(map(type, keys)) == {int}:
            with suppress(OverflowError):
                keys = keys.astype(np.int64)
        return keys[rows], keys[cols], values

    def list_to_keys(self, indices):
        """The label of each of these rows: a list or an array of row numbers."""
        if indices is None:
            return None
        if isinstance(indices, np.ndarray):
            if indices.dtype == bool:  # else rows 0 and 1
                raise TypeError("Expected row numbers; np.flatnonzero gives those of a bool array")
            indices = indices.tolist()  # Python's integers are the faster index
        elif output_type(indices) is Vector:  # are they its indices or its values?
            raise TypeError(
                "Expected a list or an array of row numbers; got a Vector. `G.vector_to_list(v)` "
                "gives the nodes in it. If its values are row numbers, use "
                "`G.vector_to_dict(v, values_are_keys=True)`"
            )
        id_to_key = self.id_to_key
        return [id_to_key[idx] for idx in indices]

    def set_to_vector(self, nodes, *, ignore_extra=False):
        """A Vector with True at each of `nodes`: a set or list of labels, or a Vector.

        In a Vector of bools, False means that the node is not one of them. A label that is not a
        node raises KeyError, or is left out with `ignore_extra=True`.
        """
        if nodes is None:
            return None
        ids = None
        if ignore_extra and output_type(nodes) is not Vector:
            if not isinstance(nodes, set):
                nodes = set(python_items(nodes))
            if isinstance(self._key_to_id, IdLabels):
                ids = self._key_to_id.ids_of(nodes)
            if ids is None:
                nodes = nodes & self._key_to_id.keys()
        if ids is None:
            ids = self.list_to_ids(nodes)
        return vector_from_ids(ids, size=len(self))

    def vector_to_dict(self, v, *, nodes=None, fill_value=None, values_are_keys=False):
        """`v` as a dict by node, with `fill_value` at the nodes it lacks.

        `nodes`, a list of labels or a Vector, says which nodes to have in it, in that order; by
        default all. If the values are row numbers, `values_are_keys=True` gives the nodes of those
        rows.
        """
        _check_size(self, v)
        id_to_key = self.id_to_key
        if nodes is None:
            nodes = id_to_key
        else:
            ids = self.list_to_ids(nodes)
            nodes = self.list_to_keys(ids)
            v = v[ids].new()
        places, values = v.to_coo()
        full = len(places) == len(nodes)
        others = {} if full or fill_value is None else dict.fromkeys(nodes, fill_value)
        return _by_node(others, places, values, nodes, id_to_key if values_are_keys else None)

    def matrix_to_dicts(self, A, *, fill_value=None, values_are_keys=False):
        """`A` as a dict of dicts by node, as `vector_to_dict` makes one of each row.

        Without a `fill_value`, a node whose row is empty is left out. An entry takes about 60
        bytes.
        """
        n = len(self)
        if A.shape != (n, n):
            raise ValueError(
                f"The Matrix is {A.nrows} x {A.ncols}, and the graph has {n} nodes. If each row "
                "answers for a source or a seed, `G.vector_to_dict(A[i, :])` has row `i`"
            )
        id_to_key = list(self)  # so that all rows have the same objects as keys, also for a range
        others = {} if fill_value is None else dict.fromkeys(id_to_key, fill_value)
        names = id_to_key if values_are_keys else None
        indptr, ids, values = A.to_csr()
        return {
            node: _by_node(others, ids[i:j], values[i:j], id_to_key, names)
            for node, (i, j) in zip(id_to_key, pairwise(indptr.tolist()), strict=True)
            if i < j or fill_value is not None
        }

    def vector_to_list(self, v):
        """The nodes in `v`, in the order of `list(G)`.

        They are the nodes with a value, even 0. In a Vector of bools they are those with True, as
        where an algorithm takes a set: `G.vector_to_list(ga.core_number(G) >= 3)`.
        """
        _check_size(self, v)
        return self.list_to_keys(ids_of(self._key_to_id, v))

    def vector_to_set(self, v):
        """The nodes in `v`, those of `vector_to_list`, as a set."""
        return set(self.vector_to_list(v))

    def _cacheit(self, key, func, *args, **kwargs):
        cache = self._cache  # one dict throughout: another thread may call `clear_cache`
        if key in cache:
            return cache[key]
        rv = func(*args, **kwargs)
        _finish(rv)
        return cache.setdefault(key, rv)  # the first thread's, if two computed it

    def subgraph_of(self, A, indices=None, *, weight=AUTO, cls=None):
        """The graph of `A`, whose nodes are this graph's (at `indices`), with this graph's data.

        `indices` is a list or an array of different row numbers of this graph, and `A` has a row
        and a column for each. For an undirected graph it must be symmetric, which only
        `with_matrix` checks.

        `weight` is what the values of `A` are, by default what this graph's are. The result is a
        `cls`, by default what this graph is.
        """
        key_to_id = self._key_to_id
        if indices is not None:
            hint = "`np.flatnonzero` gives those of a mask, and `G.list_to_ids` those of labels"
            rows = _build.row_numbers(indices, "indices", hint)
            if rows.size and rows.max() >= len(self):
                raise ValueError(f"indices has row {rows.max()}, but there are {len(self)} nodes")
            key_to_id = {key: i for i, key in enumerate(self.list_to_keys(rows))}
            if len(key_to_id) < len(rows):
                raise ValueError("indices has a row more than once")
        n = len(key_to_id)
        if A.shape != (n, n):
            raise ValueError(f"There are {n} nodes, and the matrix is {A.nrows} x {A.ncols}")
        rv = (cls or self)._of(A, self._weight if weight is AUTO else weight, key_to_id)
        rv.graph.update(self.graph)
        rv._node_attrs = {
            name: {node: column[node] for node in rv if node in column}
            for name, column in self._node_attrs.items()
        }
        return rv

    def _relabeled(self, labels, A=None):
        """The graph of `A`, or of this one's matrix, with this graph's data and other `labels`.

        There is a label for each node of this graph. Of nodes with the same one, which `A` must
        have as one, the last gives its data.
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

    # NetworkX methods
    @property
    def name(self):
        return self.graph.get("name", "")

    @name.setter
    def name(self, s):
        self._A.name = s
        self.graph["name"] = s

    @property
    def matrix(self):
        return self._A

    # What NetworkX code reads of a graph, for walking it node by node: its own views and methods,
    # which read `_node` and `_adj` and need NetworkX installed.
    @property
    def _node(self):
        return Nodes(self._key_to_id, self._node_attrs)

    @_node.setter
    def _node(self, _value):
        # NetworkX makes a view by setting the parts of an empty graph. Those of `subgraph_view`
        # begin with two filters, and by them this becomes a graph of its own.
        if not hasattr(self, "_NODE_OK"):
            raise NotImplementedError(
                f"NetworkX cannot make this view of a ga.{type(self).__name__}. `reverse`, "
                "`to_directed` and `to_undirected` give a new graph, and `to_networkx` one that "
                "NetworkX can view."
            )
        G = self._graph._filtered(self._NODE_OK, self._EDGE_OK)
        self.__dict__ = G.__dict__ | {"frozen": True}

    @property
    def _adj(self):
        return self._cacheit("adjacency", lambda: Adjacency(self, self._A))

    _adj = _adj.setter(_set_by_a_view)

    @property
    def nodes(self):
        return import_networkx("nodes").classes.reportviews.NodeView(self)

    @property
    def edges(self):
        return import_networkx("edges").classes.reportviews.EdgeView(self)

    @property
    def degree(self):
        return import_networkx("degree").classes.reportviews.DegreeView(self)

    @property
    def adj(self):
        """`{node: {neighbor: edge data}}`, read-only.

        The first use of this, `G[node]`, `edges`, `degree` or `neighbors` copies the edges into
        arrays, as large as the matrix, that the graph keeps until `clear_cache()`. A directed
        graph does so again for `pred`, `in_edges`, `in_degree` and `degree`. To work on a whole
        graph, use an algorithm or `G.matrix`.
        """
        return self._adj

    def __getitem__(self, n):
        return self._adj[n]

    adjacency = _from_networkx("adjacency")
    get_edge_data = _from_networkx("get_edge_data")
    nbunch_iter = _from_networkx("nbunch_iter")
    neighbors = _from_networkx("neighbors")

    def size(self, weight=None):
        if weight is None:
            return self.number_of_edges()
        nx = import_networkx("size")
        return nx.Graph.size(self, weight)

    def subgraph(self, nodes):
        """A new graph of the given nodes and the edges between them; NetworkX returns a view.

        `nodes` may be a single node or a Vector, and those not in the graph are ignored.
        """
        if nodes is None:
            nodes = self
        elif output_type(nodes) is Vector:
            nodes = self.list_to_keys(self.list_to_ids(nodes))
        elif nodes in self:
            nodes = [nodes]
        nodes = python_items(nodes)
        try:
            ids = sorted({self._key_to_id[node] for node in nodes if node in self._key_to_id})
        except TypeError as exc:
            try:
                from networkx import NetworkXError
            except ModuleNotFoundError:
                NetworkXError = TypeError
            raise NetworkXError(f"{nodes!r} is neither a node nor a collection of nodes") from exc
        rows = np.array(ids, np.uint64)
        return self.subgraph_of(self._A[rows, rows].new(), rows)

    edge_subgraph = _from_networkx("edge_subgraph")

    def _filtered(self, node_ok, edge_ok):
        """A new graph of the nodes and edges for which these functions are true."""
        from networkx.classes.filters import no_filter

        G = self.subgraph([node for node in self if node_ok(node)])
        if edge_ok is no_filter:
            return G
        ids = G._key_to_id
        edges = [(ids[u], ids[v]) for u, v in G.edges if edge_ok(u, v)]
        rows, cols = np.array(edges, np.uint64).reshape(-1, 2).T
        mask = Matrix.from_coo(rows, cols, True, nrows=len(G), ncols=len(G))
        if not G.is_directed():
            mask = monoid.any(mask | mask.T).new()
        return G.subgraph_of(G._A.dup(mask=mask.S))

    def copy(self, as_view=False):
        """A new graph with a Matrix of its own, for a change to its values, and this one's data.

        As in NetworkX, the dicts of attributes are new and the values in them are not copied.
        `as_view=True` gives a new graph too, as for `to_directed`.
        """
        return self.subgraph_of(self._A.dup())

    def to_directed(self, as_view=False):
        """A new directed graph, with an edge in both directions for each undirected one.

        `as_view=True` gives a new graph too. The nodes and edges of a graph cannot be changed, so
        a view would differ only after changes to its data or its matrix.
        """
        return self._copied(self._A.dup(), ga.DiGraph)

    def to_undirected(self, as_view=False):
        """A new undirected graph; also with `as_view=True`, as for `to_directed`."""
        return self._copied(self._A.dup(), Graph)

    def _copied(self, A, cls, *, weight=AUTO):
        """A `cls` of `A` with this graph's nodes and copies of its data, as NetworkX makes one."""
        rv = cls._of(A, self._weight if weight is AUTO else weight, self._key_to_id)
        rv.graph.update(deepcopy(self.graph))
        rv._node_attrs = {
            name: {node: deepcopy(value) for node, value in column.items()}
            for name, column in self._node_attrs.items()
        }
        return rv

    def with_matrix(self, A):
        """A new graph of the same nodes with the matrix `A`, as in `G.with_matrix(1 / G.matrix)`.

        It has the labels of this graph, its data and that of its nodes. `A` has a row and a column
        for each node, in this graph's order, and may have other edges. As for the class, its values
        are weights unless they are bools, and that of an undirected graph must be symmetric.

        To keep the edges above 0.5, pass `G.matrix.select(">", 0.5)`. `G.matrix > 0.5` has an entry
        for every edge, True or False, and each entry is an edge.
        """
        G = type(self)(A.new() if hasattr(A, "new") else A)  # an expression, or `A.T`
        weight = None if G._weight is None else self._weight or G._weight
        return self.subgraph_of(G._A, weight=weight)

    def without_self_loops(self):
        """A new graph with the same nodes, and the edges that join two different ones."""
        return self.subgraph_of(select.offdiag(self._A).new())

    def with_edges(self, source, target, values=None, *, dup_op=None):
        """A new graph that also has the edges between `source[k]` and `target[k]`.

        The arguments are as for `from_edges`. New names become nodes, after those of this graph.

        An edge that this graph has gets the new value, or keeps its own if there are no `values`.
        With a `dup_op`, its own value is combined with the new ones, as if it were the first of
        them: "plus" adds to it, and "min" keeps the smallest of all. As in `from_edges`, an edge
        without a value then counts 1, so "plus" goes on counting. In a graph without weights,
        giving `values` or a `dup_op` makes every other edge weigh 1.

        Raises OverflowError if no type holds all weights exactly, such as 2**53 + 1 and 0.5.
        """
        _check_lists(self, source, target)
        if values is None and dup_op is not None:
            values = 1  # as in `from_coo`
        weight = {} if values is None or self._weight is None else {"weight": self._weight}
        source, target, labels = _build.number_ends(source, target)
        if dup_op is not None:
            source, target, values = _build.after_old_edges(self, source, target, labels, values)
        edges = self.from_coo(source, target, values, id_to_key=labels, dup_op=dup_op, **weight)
        rv = ga.compose(self, edges)
        rv._A.name = self._A.name
        return rv

    def without_edges(self, source, target):
        """A new graph with the same nodes, and no edge between `source[k]` and `target[k]`.

        It is no error if there was none, but it is a KeyError if a name is not in the graph.
        """
        _check_lists(self, source, target)
        check_pairs(source=source, target=target)
        rows, cols = self.list_to_ids(source), self.list_to_ids(target)
        if len(rows) != len(cols):
            raise ValueError(f"There are {len(rows)} sources and {len(cols)} targets")
        mask = Matrix.from_coo(rows, cols, True, nrows=len(self), ncols=len(self))
        if not self.is_directed():
            mask = monoid.any(mask | mask.T).new()
        return self.subgraph_of(self._A.dup(mask=~mask.S))

    def without_nodes(self, nodes):
        """A new graph without these nodes and their edges; the others keep their order.

        It is a KeyError if a node is not in the graph.
        """
        _check_lists(self, nodes)
        rows = np.delete(np.arange(len(self)), self.list_to_ids(nodes))
        return self.subgraph_of(self._A[rows, rows].new(), rows)

    def has_node(self, n):
        return n in self

    def has_edge(self, u, v):
        try:
            return (self._key_to_id[u], self._key_to_id[v]) in self._A
        except KeyError:
            return False

    def number_of_edges(self, u=None, v=None):
        if u is not None:
            self._key_to_id[u]  # the KeyError of an absent node
            return int(self.has_edge(u, v))
        if self.is_directed():
            return self._A.nvals
        return (self._A.nvals + self.get_property("diag").nvals) // 2

    def __iter__(self):
        return iter(self._key_to_id)

    def __contains__(self, n):
        try:
            return n in self._key_to_id
        except TypeError:
            return False

    def __len__(self):
        return self._A.nrows

    def number_of_nodes(self):
        return self._A.nrows

    def order(self):
        return self._A.nrows

    def is_multigraph(self):
        return False

    def is_directed(self):
        return False


__all__ = ["Graph"]
