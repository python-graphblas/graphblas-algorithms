import graphblas as gb
import numpy as np
from graphblas import Matrix

import graphblas_algorithms as ga

from . import _utils
from ._adjacency import Adjacency, Nodes


def to_undirected_graph(G, weight=None, dtype=None):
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
            return Graph.from_networkx(G, weight=weight, dtype=dtype)
    except ImportError:
        pass

    raise TypeError


def _from_networkx(name):
    """A method of NetworkX's graph classes that needs only what `Graph` defines."""

    def method(self, *args, **kwargs):
        import networkx as nx

        cls = nx.DiGraph if self.is_directed() else nx.Graph
        return getattr(cls, name)(self, *args, **kwargs)

    method.__name__ = name
    return method


class Graph:
    __networkx_backend__ = "graphblas"
    graph_attr_dict_factory = dict
    _weight = "weight"  # for a graph that was pickled before graphs had this attribute

    def __init__(self, incoming_graph_data=None, *, key_to_id=None, weight=_utils.PRESERVE, **attr):
        """Wrap a square adjacency Matrix, without copying it.

        What is computed from the Matrix is kept for later calls, so call `clear_cache` after
        changing its entries. Do not change its size.

        `weight` names the edge attribute the values are. A call that asks for that attribute
        reads them, and any other call reads 1 for every edge. By default the values are the
        attribute "weight". With `weight=None`, or by default for a BOOL Matrix, the Matrix only
        says which edges exist.
        """
        if incoming_graph_data is not None:
            # Does not copy if A is a Matrix!
            A = gb.core.utils.ensure_type(incoming_graph_data, Matrix)
            if A.nrows != A.ncols:
                raise ValueError(f"Adjacency matrix must be square; got {A.nrows} x {A.ncols}")
        else:
            A = Matrix()
        self.graph_attr_dict_factory = self.graph_attr_dict_factory
        self.graph = self.graph_attr_dict_factory()  # dictionary for graph attributes
        self.graph.update(attr)

        # Graphblas-specific properties
        self._A, self._weight = _utils.edge_values(A, weight)
        if key_to_id is None:
            key_to_id = {i: i for i in range(A.nrows)}
        self._key_to_id = key_to_id
        self._id_to_key = None
        self._cache = {}

    # Graphblas-specific methods
    def clear_cache(self):
        """Forget what was computed from the Matrix, as after changing it."""
        self._cache = {}

    from_networkx = classmethod(_utils.from_networkx)
    id_to_key = property(_utils.id_to_key)
    get_property = _utils.get_property
    get_properties = _utils.get_properties
    dict_to_vector = _utils.dict_to_vector
    list_to_vector = _utils.list_to_vector
    list_to_mask = _utils.list_to_mask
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

    # What NetworkX code reads of a graph. NetworkX's own views and methods, which are used here,
    # read `_node` and `_adj`.
    @property
    def _node(self):
        return Nodes(self._key_to_id)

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
        return self._adj

    def __getitem__(self, n):
        return self._adj[n]

    adjacency = _from_networkx("adjacency")
    get_edge_data = _from_networkx("get_edge_data")
    nbunch_iter = _from_networkx("nbunch_iter")
    neighbors = _from_networkx("neighbors")
    size = _from_networkx("size")

    def subgraph(self, nodes):
        """A new graph of the given nodes and the edges between them; NetworkX returns a view."""
        ids = sorted({self._key_to_id[node] for node in self.nbunch_iter(nodes)})
        rows = np.array(ids, np.uint64)
        A = self._A[rows, rows].new()
        rv = type(self)(A, key_to_id=self.renumber_key_to_id(ids), weight=self._weight)
        rv.graph.update(self.graph)
        return rv

    def has_node(self, n):
        return n in self

    def has_edge(self, u, v):
        return u in self and v in self and (self._key_to_id[u], self._key_to_id[v]) in self._A

    def number_of_edges(self, u=None, v=None):
        if u is not None:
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
