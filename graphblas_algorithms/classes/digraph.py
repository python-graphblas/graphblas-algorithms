from graphblas import binary, dtypes, monoid, select

from . import _utils
from ._adjacency import Adjacency
from .graph import Graph, _from_networkx, _set_by_a_view


def to_graph(G, weight=None, dtype=None, node_attrs=()):
    """`G` as the functions of `nxapi` read it: with its values only if `weight` names them.

    `G` is a graph of this package or of NetworkX.
    """
    if not isinstance(G, Graph):
        if not hasattr(G, "is_directed"):  # NetworkX does not look at the graphs in a list
            text = "Expected a graph; got {}. Pass a Matrix as ga.Graph or ga.DiGraph"
            raise TypeError(text.format(type(G).__name__))
        cls = DiGraph if G.is_directed() else Graph
        return cls.from_networkx(G, weight=weight, dtype=dtype, node_attrs=node_attrs)
    G = _utils.drop_unrequested_values(G, weight)
    if (
        dtype is not None
        and G._A.dtype.np_type.kind == "c"
        and dtypes.lookup_dtype(dtype).np_type.kind in "iuf"
    ):
        # GraphBLAS would drop the imaginary parts without a word
        raise TypeError("The edge weights must be real numbers, not complex")
    return G


def to_directed_graph(G, weight=None, dtype=None):
    """`to_graph` for a directed graph."""
    G = to_graph(G, weight, dtype)
    if not G.is_directed():
        raise TypeError("Expected a directed graph")
    return G


class DiGraph(Graph):
    @property
    def _succ(self):
        return self._adj

    @property
    def _pred(self):
        return self._cacheit("predecessors", lambda: Adjacency(self, self.get_property("AT")))

    succ = _succ
    pred = _pred
    _succ = _succ.setter(_set_by_a_view)
    _pred = _pred.setter(_set_by_a_view)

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
        """A new undirected graph of the same edges, or of those in both directions (`reciprocal`).

        As in NetworkX, if the two directions of an edge hold different values, the edge out of the
        later node wins. NetworkX's view keeps both, so `as_view=True` is an error for such a graph,
        and gives a new graph for any other.
        """
        A = self._A
        L = select.tril(A).new()
        U = select.triu(A).new()
        if as_view and binary.ne(L & U.T).new().reduce_scalar(monoid.lor).get(False):
            raise NotImplementedError(
                "An undirected view of this graph would have two weights for one edge: use "
                "`G.to_undirected()`, which picks one"
            )
        B = binary.first(L & U.T if reciprocal else L | U.T).new()  # then mirror it
        return self._copied(binary.any(B | B.T).new(name=name), Graph)

    def reverse(self, copy=True):
        # `__init__` refuses a TransposedMatrix, so `copy=False` gets a copy too; a backend
        # graph has no way to mutate its edges, so a caller cannot tell the two apart.
        return self._copied(self._A.T.new(), type(self))


__all__ = ["DiGraph"]
