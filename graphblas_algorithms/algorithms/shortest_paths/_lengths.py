"""What a graph's values are as lengths, and which edges a path may take."""

import numpy as np
from graphblas import select

from .._bfs import walk
from .._helpers import checked_sum_type
from ..components import is_connected, is_strongly_connected
from ..exceptions import NoPath, PointlessConcept


def equal_weight(G):
    """What every edge weighs if that is one positive finite number, or None.

    Then a length is that number times a number of steps. It is 1 on an unweighted graph.
    """
    A = G._A
    if A.nvals == 0:
        return 1
    if not G.get_property("is_iso"):
        return None
    weight = G.get_property("iso_value").get()
    if isinstance(weight, complex) or not 0 < weight < np.inf:
        return None
    if A.nvals <= A.nrows and G.get_property("offdiag").nvals == 0:
        # No path takes a self-loop, and the type of the lengths need not hold its weight
        return 1
    return weight


def length_dtype(G, A, dtype=None):
    """`dtype`, a float type, or else the lengths' dtype over `A`: `G` without self-loops.

    A graph with no edge between two nodes has only zero lengths, NetworkX's integer 0. Other
    lengths are added as `checked_sum_type` says, which raises OverflowError where integer ones
    could reach 2**63.
    """
    if dtype is not None:
        return dtype
    return int if A.nvals == 0 else checked_sum_type(G, "path")


def add_weights(lengths, weights):
    """The lengths of paths that go one edge on.

    With an edge of inf a path is inf long, also if another is -inf, where NumPy gives NaN. No
    weight may be NaN, as it would count as inf: see `without_nan`.
    """
    with np.errstate(invalid="ignore", over="ignore"):
        lengths = lengths + weights
    return np.fmin(lengths, np.inf) if lengths.dtype.kind == "f" else lengths


def without_nan(G):
    """`G`, or a copy without the edges whose weight is NaN: no path is shorter for taking one."""
    return _keep_edges(G, "without_nan", select.valuele)


def without_nan_and_inf(G):
    """`G`, or a copy without the edges whose weight is NaN or inf.

    With them gone, a node that only an infinite path reaches counts as not reached.
    """
    return _keep_edges(G, "without_nan_and_inf", select.valuelt)


def _keep_edges(G, name, compare):
    if G._A.dtype.np_type.kind != "f":
        return G

    def compute():
        A = compare(G._A, np.inf).new()  # false for NaN, whichever way it compares
        if A.nvals == G._A.nvals:
            return None
        return G._of(A, G._weight, G._key_to_id)

    H = G._cacheit(name, compute)
    return G if H is None else H


def every_pair_has_a_length(G):
    """Whether every node reaches every node: one reaches all, and all reach it."""
    n = len(G)
    if n == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    G = without_nan(G)  # no path takes an edge of NaN
    directions = ("out", "in") if G.is_directed() else ("out",)
    return all(walk(G, [0], direction=direction)[0].nvals == n for direction in directions)


def reverse(G):
    """`G` with every edge turned round, over its cached transpose; an undirected `G` itself."""
    if not G.is_directed():
        return G

    def compute():
        rv = G._of(G.get_property("AT"), G._weight, G._key_to_id)
        rv._cache["AT"] = G.get_property("A")
        return rv

    return G._cacheit("reverse", compute)


def not_connected(G):
    """The error of a measure that needs a path from every node to every other, and found none."""
    if (is_strongly_connected if G.is_directed() else is_connected)(G):
        return NoPath(
            "A weight is NaN. Such an edge is not used, and the others do not connect the graph"
        )
    if G.is_directed():
        return NoPath(
            "Some node cannot reach some other. ga.strongly_connected_components gives the parts "
            "of the graph in which each node reaches all the others"
        )
    return NoPath("The graph is not connected. ga.connected_components gives its parts")
