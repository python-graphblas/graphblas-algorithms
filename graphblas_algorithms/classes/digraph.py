from graphblas import binary, dtypes, monoid, select

import graphblas_algorithms as ga

from ._adjacency import Adjacency
from ._networkx import convert_networkx, import_networkx
from ._properties import check_real
from ._values import as_operator, drop_unrequested_values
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
        return convert_networkx(cls, G, weight, dtype, node_attrs)
    G = drop_unrequested_values(G, weight)
    if dtype is not None and dtypes.lookup_dtype(dtype).np_type.kind in "iuf":
        check_real(G._A, "The edge weights")
    return G


def to_directed_graph(G, weight=None):
    """`to_graph` for a function that has no meaning on undirected graphs."""
    G = to_graph(G, weight)
    if not G.is_directed():
        raise NotImplementedError("Expected a directed graph")
    return G


def to_undirected_graph(G, weight=None, node_attrs=()):
    """`to_graph` for a function that has no meaning on directed graphs.

    For a graph of its own, NetworkX gives the answer itself after a NotImplementedError.
    """
    G = to_graph(G, weight, node_attrs=node_attrs)
    if G.is_directed():
        raise NotImplementedError("Expected an undirected graph")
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
        return import_networkx("edges").classes.reportviews.OutEdgeView(self)

    out_edges = edges

    @property
    def in_edges(self):
        return import_networkx("in_edges").classes.reportviews.InEdgeView(self)

    @property
    def degree(self):
        return import_networkx("degree").classes.reportviews.DiDegreeView(self)

    @property
    def in_degree(self):
        return import_networkx("in_degree").classes.reportviews.InDegreeView(self)

    @property
    def out_degree(self):
        return import_networkx("out_degree").classes.reportviews.OutDegreeView(self)

    successors = _from_networkx("successors")
    predecessors = _from_networkx("predecessors")
    has_successor = _from_networkx("has_successor")
    has_predecessor = _from_networkx("has_predecessor")

    def is_directed(self):
        return True

    def to_undirected(self, reciprocal=False, as_view=False, *, dup_op=None, name=None):
        """A new undirected graph of the same edges, or of those in both directions (`reciprocal`).

        `dup_op` combines the weights of two nodes with an edge in each direction, as in
        `from_edges`: "min" keeps the smaller, as for lengths, and "plus" adds them, as for amounts
        sent both ways. By default, as in NetworkX, the edge out of the later node wins, and the
        other weight is lost. A self-loop is one edge and keeps its weight. In a graph without
        weights each edge counts 1 if there is a `dup_op`, so "plus" gives 2 for both directions.

        NetworkX's view keeps both weights, so with `as_view=True` it is an error if they differ and
        there is no `dup_op`. Otherwise that gives a new graph too.
        """
        if isinstance(reciprocal, str):  # as if it came first
            raise TypeError(f"For the weights, pass `dup_op={reciprocal!r}`, by name")
        A = self._A
        dup_op = as_operator(dup_op)
        picks_one = getattr(dup_op, "name", dup_op) in {
            None,
            "any",
            "first",
            "second",
            "min",
            "max",
        }
        if not picks_one:  # as int8, 100 + 100 is -56
            kind = "product" if getattr(dup_op, "name", None) == "times" else "pair"
            A = A.dup(ga.algorithms._helpers.checked_sum_type(self, kind))
        L = select.tril(A).new()
        U = select.triu(A).new()
        if dup_op is None:
            if as_view and binary.ne(L & U.T).new().reduce_scalar(monoid.lor).get(False):
                raise NotImplementedError(
                    "An undirected view of this graph would have two weights for one edge: use "
                    "`G.to_undirected()`, which picks one, or give it a `dup_op` to combine them"
                )
            B = binary.first(L & U.T if reciprocal else L | U.T).new()
        else:
            combine = U.T.ewise_mult if reciprocal else U.T.ewise_add
            B = combine(L, dup_op).new()
            loops = select.diag(A).new()  # in both halves, but one edge
            B(loops.S) << loops
        B = binary.any(B | B.T).new(name=name)  # the other half too
        weight = self._weight if dup_op is None else self._weight or "weight"
        return self._copied(B, Graph, weight=weight)

    def reverse(self, copy=True):
        # `copy=False` gives a new graph too, as `as_view=True` does for `to_directed`
        return self._copied(self._A.T.new(), type(self))


__all__ = ["DiGraph"]
