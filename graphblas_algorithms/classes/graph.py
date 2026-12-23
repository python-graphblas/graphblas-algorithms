from collections.abc import Iterable
from copy import deepcopy

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, monoid, select
from graphblas.core.utils import output_type

import graphblas_algorithms as ga

from . import _utils
from ._adjacency import Adjacency, Nodes
from ._utils import import_networkx


def to_undirected_graph(G, weight=None, dtype=None, node_attrs=()):
    """`to_graph` for an undirected graph."""
    from .digraph import to_graph

    G = to_graph(G, weight, dtype, node_attrs)
    if G.is_directed():
        raise TypeError("Expected an undirected graph")
    return G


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
        return f"use `ga.{cls.__name__}.from_networkx` for a NetworkX graph"
    if package == "pandas":
        way = f"use `ga.{cls.__name__}.from_edges` for the columns of a {kind.__name__}"
        if hasattr(data, "columns"):
            way += ", or `from_dense` if it has a row and a column for each node"
        return way
    if package == "scipy":
        return "use `graphblas.io.from_scipy_sparse` to make one of a SciPy array"
    if package == "numpy":
        return f"use `ga.{cls.__name__}.from_dense` for an array"
    return (
        f"got {kind.__name__}. Use `from_edges` for edges between labeled nodes, and `from_coo` "
        "for edges between row numbers"
    )


def _check_lists(G, *args):
    """Refuse one name in place of a list. A string would be read letter by letter."""
    for nodes in args:
        is_one = isinstance(nodes, str) or _utils.has_label(G._key_to_id, nodes)
        if is_one or not isinstance(nodes, Iterable):
            hint = f"For one node, give [{nodes!r}]"
            raise TypeError(f"Expected a list of nodes; got {nodes!r}. {hint}")


def _set_by_a_view(self, _value):
    """Do nothing: by now, the setter of `_node` has made the whole graph."""
    if not getattr(self, "frozen", False):
        raise AttributeError("The edges of this graph are `G.matrix`")


class Graph:
    """A graph whose edges are a GraphBLAS Matrix, for this package's and NetworkX's functions.

    To draw it, pass `G.to_networkx()`: NetworkX's layouts take a graph that is not a `nx.Graph`
    as a list of nodes, and leave out its edges without a word.
    """

    __networkx_backend__ = "graphblas"
    graph_attr_dict_factory = dict

    def __init__(
        self,
        incoming_graph_data=None,
        *,
        key_to_id=None,
        id_to_key=None,
        weight=_utils.AUTO,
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
        A, weight = _utils.edge_values(A, weight)
        if not assume_symmetric and not self.is_directed():
            _utils.check_symmetric(A, values=weight is not None)
        self._set(A, weight, *_utils.label_rows(A.nrows, key_to_id, id_to_key))
        self.graph.update(attr)

    def _set(self, A, weight, key_to_id, id_to_key):
        self.graph_attr_dict_factory = self.graph_attr_dict_factory
        self.graph = self.graph_attr_dict_factory()  # dictionary for graph attributes

        # Graphblas-specific properties
        A.wait()  # see `_finish`
        self._A = A
        self._weight = weight
        self._key_to_id = _utils.Labels(key_to_id) if type(key_to_id) is dict else key_to_id
        self._id_to_key = id_to_key
        self._node_attrs = {}  # {attribute: {node: value}}
        self._cache = {}

    # Graphblas-specific methods
    @classmethod
    def _of(cls, A, weight, key_to_id=None):
        """A graph of parts that are known to fit together, for this package's own use."""
        rv = cls.__new__(cls)
        A, weight = _utils.edge_values(A, weight)
        rv._set(A, weight, _utils.IdLabels(A.nrows) if key_to_id is None else key_to_id, None)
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
        self._A, self._weight = _utils.edge_values(self._A, self._weight)
        self._A.wait()  # see `_finish`
        self._key_to_id, _ = _utils.label_rows(self._A.nrows, self._key_to_id, None)

    def __str__(self):
        named = f" named {self.name!r}" if self.name else ""
        nodes, edges = self.number_of_nodes(), self.number_of_edges()
        return f"{type(self).__name__}{named} with {nodes} nodes and {edges} edges"

    def clear_cache(self):
        """Forget what was computed from `G.matrix`, as after changing its entries."""
        self._A.wait()  # see `_finish`
        self._cache = {}

    from_networkx = classmethod(_utils.from_networkx)
    from_coo = classmethod(_utils.from_coo)
    from_edges = classmethod(_utils.from_edges)
    from_dense = classmethod(_utils.from_dense)
    id_to_key = property(_utils.id_to_key)
    get_property = _utils.get_property
    get_properties = _utils.get_properties
    dict_to_vector = _utils.dict_to_vector
    list_to_vector = _utils.list_to_vector
    list_to_mask = _utils.list_to_mask
    keys_by_id = _utils.keys_by_id
    list_to_ids = _utils.list_to_ids
    list_to_keys = _utils.list_to_keys
    matrix_to_nodenodemap = _utils.matrix_to_nodenodemap
    set_to_vector = _utils.set_to_vector
    to_networkx = _utils.to_networkx
    to_edges = _utils.to_edges
    vector_to_dict = _utils.vector_to_dict
    vector_to_list = _utils.vector_to_list
    vector_to_nodemap = _utils.vector_to_nodemap
    vector_to_nodeset = _utils.vector_to_nodeset
    vector_to_set = _utils.vector_to_set
    _cacheit = _utils._cacheit
    renumber_key_to_id = _utils.renumber_key_to_id
    subgraph_of = _utils.subgraph_of
    _relabeled = _utils._relabeled

    # NetworkX methods
    def to_directed_class(self):
        return ga.DiGraph

    def to_undirected_class(self):
        return Graph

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
        try:
            ids = sorted({self._key_to_id[node] for node in nodes if node in self._key_to_id})
        except TypeError as exc:
            from networkx import NetworkXError

            raise NetworkXError(f"{nodes!r} is neither a node nor a collection of nodes") from exc
        rows = np.array(ids, np.uint64)
        return self.subgraph_of(self._A[rows, rows].new(), ids)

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

    def _copied(self, A, cls):
        """A `cls` of `A` with this graph's nodes and copies of its data, as NetworkX makes one."""
        rv = cls._of(A, self._weight, self._key_to_id)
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
        n = len(G)
        if n != len(self):
            raise ValueError(f"The graph has {len(self)} nodes, and the matrix is {n} x {n}")
        weight = None if G._weight is None else self._weight or G._weight
        return self.subgraph_of(G._A, weight=weight)

    def without_self_loops(self):
        """A new graph with the same nodes, and the edges that join two different ones."""
        return self.subgraph_of(select.offdiag(self._A).new())

    def with_edges(self, source, target, values=None, *, dup_op=None):
        """A new graph that also has the edges between `source[k]` and `target[k]`.

        The arguments are as for `from_edges`. New names become nodes, after those of this graph. An
        edge that this graph has gets the new value, or keeps its own if there are no `values`. In a
        graph without weights, giving `values` makes every other edge weigh 1.
        """
        _check_lists(self, source, target)
        weight = {} if values is None or self._weight is None else {"weight": self._weight}
        edges = self.from_edges(source, target, values, dup_op=dup_op, **weight)
        rv = ga.compose(self, edges)
        rv._A.name = self._A.name
        return rv

    def without_edges(self, source, target):
        """A new graph with the same nodes, and no edge between `source[k]` and `target[k]`.

        It is no error if there was none, but it is a KeyError if a name is not in the graph.
        """
        _check_lists(self, source, target)
        _utils.check_pairs(source=source, target=target)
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
