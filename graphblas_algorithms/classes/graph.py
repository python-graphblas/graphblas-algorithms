import graphblas as gb
import numpy as np
from graphblas import Matrix, select

import graphblas_algorithms as ga

from . import _utils
from ._adjacency import Adjacency, Nodes


def to_undirected_graph(G, weight=None, dtype=None, node_attrs=()):
    # We should do some sanity checks here to ensure we're returning a valid undirected graph
    if isinstance(G, Graph):
        return _utils.drop_unrequested_values(G, weight)
    try:
        return _utils.drop_unrequested_values(Graph(G), weight)
    except TypeError:
        pass

    try:
        import networkx as nx

        if isinstance(G, nx.Graph):
            return Graph.from_networkx(G, weight=weight, dtype=dtype, node_attrs=node_attrs)
    except ImportError:
        pass

    raise TypeError


# The methods of a NetworkX graph that change it, or make a copy to change
_CHANGES = {
    "add_edge",
    "add_edges_from",
    "add_node",
    "add_nodes_from",
    "add_weighted_edges_from",
    "clear",
    "clear_edges",
    "copy",
    "remove_edge",
    "remove_edges_from",
    "remove_node",
    "remove_nodes_from",
    "update",
}


def _from_networkx(name):
    """A method of NetworkX's graph classes that needs only what `Graph` defines."""

    def method(self, *args, **kwargs):
        import networkx as nx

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
        return f"use `ga.{cls.__name__}.from_edges` for the columns of a {kind.__name__}"
    if package == "scipy":
        return "use `graphblas.io.from_scipy_sparse` to make one of a SciPy array"
    if package == "numpy":
        return "use `graphblas.Matrix.from_dense(a, missing_value=0)` to make one of an array"
    return (
        f"got {kind.__name__}. Use `from_edges` for edges between labeled nodes, and `from_coo` "
        "for edges between row numbers"
    )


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
                f"no `{name}`. Build another with `from_edges` or `from_coo`, which take nodes "
                "without edges too, or change the graph that `to_networkx()` returns."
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
        self._key_to_id, _ = _utils.label_rows(self._A.nrows, self._key_to_id, None)

    def __str__(self):
        named = f" named {self.name!r}" if self.name else ""
        nodes, edges = self.number_of_nodes(), self.number_of_edges()
        return f"{type(self).__name__}{named} with {nodes} nodes and {edges} edges"

    def clear_cache(self):
        """Forget what was computed from `G.matrix`, as after changing its entries."""
        self._cache = {}

    from_networkx = classmethod(_utils.from_networkx)
    from_coo = classmethod(_utils.from_coo)
    from_edges = classmethod(_utils.from_edges)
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

    @property
    def _adj(self):
        return self._cacheit("adjacency", lambda: Adjacency(self, self._A))

    @property
    def nodes(self):
        from networkx.classes.reportviews import NodeView

        return NodeView(self)

    @property
    def edges(self):
        from networkx.classes.reportviews import EdgeView

        return EdgeView(self)

    @property
    def degree(self):
        from networkx.classes.reportviews import DegreeView

        return DegreeView(self)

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
        import networkx as nx

        return nx.Graph.size(self, weight)

    def subgraph(self, nodes):
        """A new graph of the given nodes and the edges between them; NetworkX returns a view.

        `nodes` may be a single node, and those not in the graph are ignored.
        """
        if nodes is None:
            nodes = self
        elif nodes in self:
            nodes = [nodes]
        try:
            ids = sorted({self._key_to_id[node] for node in nodes if node in self._key_to_id})
        except TypeError as exc:
            from networkx import NetworkXError

            raise NetworkXError(f"{nodes!r} is neither a node nor a collection of nodes") from exc
        rows = np.array(ids, np.uint64)
        return self.subgraph_of(self._A[rows, rows].new(), ids)

    def without_self_loops(self):
        """A new graph with the same nodes, and the edges that join two different ones."""
        return self.subgraph_of(select.offdiag(self._A).new())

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
