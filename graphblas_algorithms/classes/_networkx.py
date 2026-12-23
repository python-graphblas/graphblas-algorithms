"""Graphs from NetworkX's and back."""

import warnings
from decimal import Decimal
from itertools import chain, islice
from numbers import Real

import numpy as np
from graphblas import Matrix, dtypes

from ._values import AUTO, PRESERVE, as_stored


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
            "has no value that means 'no attribute here'. `from_networkx` makes it 1, or the "
            "`default` you give"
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
    is_view = bool(rows) and not isinstance(rows[0], dict)
    dicts = rows
    if is_view:
        # It calls Python for each neighbor, so read it once, and take the sizes of the dicts behind
        # it: `_atlas` of a part of a graph, `_succ` of a directed graph without its directions
        dicts = [getattr(row, "_atlas", getattr(row, "_succ", row)) for row in rows]
    sizes = [0, *map(len, dicts)]
    values = 1
    try:
        if is_view:
            rows = [dict.fromkeys(row) if weight is None else dict(row.items()) for row in rows]
        indptr = np.cumsum([0, *map(len, rows)] if is_view else sizes, dtype=np.uint64)
        nnz = int(indptr[-1])
        if nnz == 0:
            return Matrix(float if dtype is None else dtype, len(rows), len(rows))
        cols = np.fromiter(map(key_to_id.__getitem__, chain.from_iterable(rows)), np.uint64, nnz)
        if weight is not None:
            # NumPy refuses NaN and inf where `dtype` is an integer type; SuiteSparse casts them
            np_type = None if dtype is None else dtypes.lookup_dtype(dtype).np_type
            values = np.array(
                [data.get(weight, default) for row in rows for data in row.values()], np_type
            )
            if values.dtype.kind not in "biufc" or values.ndim > 1:
                _raise_for_an_edge(G, weight, default)
            values = as_stored(values)
    finally:
        # If another thread adds or removes an edge, the rows after it are read one place off
        if len(G._adj) != len(rows) or [0, *map(len, dicts)] != sizes:
            raise RuntimeError("The graph changed while it was read")
    # Unlike `from_csr`, this does not look for a node that is twice in a row; a dict has none
    A = Matrix.ss.import_csr(
        nrows=len(rows),
        ncols=len(rows),
        indptr=indptr,
        col_indices=cols,
        values=values,
        is_iso=weight is None,
        dtype=dtype,
    )
    if A.dtype._is_udt:
        raise TypeError(f"GraphBLAS has no type for {A.dtype.np_type} numbers")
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


def from_networkx(cls, G, weight="weight", dtype=None, node_attrs=True, *, default=1):
    """Convert a NetworkX graph.

    `weight` names the edge attribute to read as the weights, of type `dtype` if it is given. Other
    edge attributes are left out. With `weight=None`, or if no edge has a "weight", the graph has no
    weights, and each edge counts 1. There is a warning if it has no "weight" but other numbers. It
    is an error if no edge has the attribute that you name.

    `default` is the weight of an edge without the attribute: 1 as in most of NetworkX's functions,
    or infinity for the capacities of a flow.

    `node_attrs` names the node attributes to keep: all of them by default, and `()` for none. The
    attributes of the graph itself, such as its name, are always kept.
    """
    _check_default(default, weight, dtype)
    rv = convert_networkx(cls, G, weight, dtype, node_attrs, default)
    if weight is None or rv._weight is not None or rv._A.nvals == 0:
        return rv
    if weight != "weight" or default != 1:
        attrs = set().union(*(data for _, _, data in G.edges(data=True)))
        found = f"They have {', '.join(sorted(map(repr, attrs)))}" if attrs else "They have none"
        raise ValueError(f"No edge has the attribute {weight!r}. {found}")
    numbers = {}  # the names, in order
    for _, _, data in islice(G.edges(data=True), 1000):  # of a large graph, that says enough
        for name, value in data.items():
            if isinstance(value, (Real, Decimal)) and not isinstance(value, bool):
                numbers[name] = True
    if numbers:
        names = ", ".join(map(repr, islice(numbers, 3)))
        warnings.warn(
            "No edge has the attribute 'weight', so each edge counts 1. There are numbers under "
            f"{names}. To use one, give its name as `weight`; to count edges, give `weight=None`",
            stacklevel=2,
        )
    return rv


def _check_default(default, weight, dtype):
    array = np.asarray(default)
    if array.ndim or array.dtype.kind not in "biufc":
        raise TypeError(f"default must be a number of a type GraphBLAS has; got {default!r}")
    if weight is None and default != 1:
        raise ValueError("default is for edges without the attribute `weight`, but that is None")
    if dtype is None or dtypes.lookup_dtype(dtype).np_type.kind not in "iu":
        return
    if array.dtype.kind == "c" or not float(default).is_integer():
        raise ValueError(f"default is {default!r}, which the integer type {dtype!r} cannot hold")


def convert_networkx(cls, G, weight, dtype=None, node_attrs=(), default=1):
    """`from_networkx` as NetworkX's functions read a graph: every edge is 1 if none has `weight`.

    If only some lack it, `default` is their value. `weight` may be `PRESERVE`.
    """
    if G.is_multigraph():
        raise NotImplementedError(
            "graphblas-algorithms does not support multigraphs: a GraphBLAS matrix holds one value "
            "per node pair, so parallel edges would be combined"
        )
    if G.is_directed() and not cls.is_directed(None):
        raise TypeError(
            f"{cls.__name__} is undirected and the given graph is directed: use "
            "DiGraph.from_networkx, or pass nx.Graph(G) to ignore the directions"
        )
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
    if node_attrs:
        rv._node_attrs = _read_node_attrs(G, node_attrs)
    rv.graph.update(G.graph)
    return rv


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
