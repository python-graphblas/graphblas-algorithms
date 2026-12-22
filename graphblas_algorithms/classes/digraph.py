from copy import deepcopy

from graphblas import binary, dtypes, select

import graphblas_algorithms as ga

from . import _utils
from ._adjacency import Adjacency
from .graph import Graph, _from_networkx


def to_directed_graph(G, weight=None, dtype=None):
    # We should do some sanity checks here to ensure we're returning a valid directed graph
    if isinstance(G, DiGraph):
        return _utils.drop_unrequested_values(G, weight)
    try:
        return _utils.drop_unrequested_values(DiGraph(G), weight)
    except TypeError:
        pass

    try:
        import networkx as nx

        if isinstance(G, nx.DiGraph):
            return DiGraph.from_networkx(G, weight=weight, dtype=dtype)
    except ImportError:
        pass
    raise TypeError


def to_graph(G, weight=None, dtype=None, node_attrs=()):
    if isinstance(G, (DiGraph, ga.Graph)):
        G = _utils.drop_unrequested_values(G, weight)
        if (
            dtype is not None
            and G._A.dtype.np_type.kind == "c"
            and dtypes.lookup_dtype(dtype).np_type.kind in "iuf"
        ):
            # GraphBLAS would drop the imaginary parts without a word
            raise TypeError("The edge weights must be real numbers, not complex")
        return G
    try:
        # Should we check if it can be undirected?
        G = DiGraph(G)
    except TypeError:
        pass
    else:
        return to_graph(G, weight, dtype)

    try:
        import networkx as nx

        if isinstance(G, nx.DiGraph):
            return DiGraph.from_networkx(G, weight=weight, dtype=dtype, node_attrs=node_attrs)
        if isinstance(G, nx.Graph):
            return ga.Graph.from_networkx(G, weight=weight, dtype=dtype, node_attrs=node_attrs)
    except ImportError:
        pass
    raise TypeError


class DiGraph(Graph):
    @property
    def _succ(self):
        return self._adj

    @property
    def _pred(self):
        return self._cacheit("predecessors", lambda: Adjacency(self, self.get_property("AT")))

    succ = _succ
    pred = _pred

    @property
    def edges(self):
        from networkx.classes.reportviews import OutEdgeView

        return OutEdgeView(self)

    out_edges = edges

    @property
    def in_edges(self):
        from networkx.classes.reportviews import InEdgeView

        return InEdgeView(self)

    @property
    def degree(self):
        from networkx.classes.reportviews import DiDegreeView

        return DiDegreeView(self)

    @property
    def in_degree(self):
        from networkx.classes.reportviews import InDegreeView

        return InDegreeView(self)

    @property
    def out_degree(self):
        from networkx.classes.reportviews import OutDegreeView

        return OutDegreeView(self)

    successors = _from_networkx("successors")
    predecessors = _from_networkx("predecessors")
    has_successor = _from_networkx("has_successor")
    has_predecessor = _from_networkx("has_predecessor")

    def is_directed(self):
        return True

    def to_undirected(self, reciprocal=False, as_view=False, *, name=None):
        if as_view:
            raise NotImplementedError("`as_view=True` is not implemented in `G.to_undirected`")
        # Edges in both directions may hold different values. As in NetworkX, the edge out of the
        # later node wins, so take the lower triangle's value first and mirror the result.
        A = self._A
        L = select.tril(A).new()
        U = select.triu(A).new()
        B = binary.first(L & U.T if reciprocal else L | U.T).new()
        B = binary.any(B | B.T).new(name=name)
        # NetworkX keeps the edge data and the graph attributes here.
        rv = Graph(B, key_to_id=self._key_to_id, weight=self._weight)
        rv.graph.update(deepcopy(self.graph))
        rv._node_attrs = self._copied_node_attrs()
        return rv

    def _copied_node_attrs(self):
        return {
            name: {node: deepcopy(value) for node, value in column.items()}
            for name, column in self._node_attrs.items()
        }

    def reverse(self, copy=True):
        # `__init__` refuses a TransposedMatrix, so `copy=False` gets a copy too; a backend
        # graph has no way to mutate its edges, so a caller cannot tell the two apart.
        A = self._A.T.new()
        rv = type(self)(A, key_to_id=self._key_to_id, weight=self._weight)
        rv.graph.update(deepcopy(self.graph))
        rv._node_attrs = self._copied_node_attrs()
        return rv


__all__ = ["DiGraph"]
