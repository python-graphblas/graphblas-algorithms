from graphblas import monoid, unary
from graphblas.semiring import any_pair, plus_first

from ._helpers import float_type
from .boundary import edge_boundary, node_boundary

__all__ = [
    "boundary_expansion",
    "conductance",
    "cut_size",
    "edge_expansion",
    "mixing_expansion",
    "node_expansion",
    "normalized_cut_size",
    "volume",
]


def cut_size(G, S, T=None, *, is_weighted=False, dtype=None):
    """The weight of the edges between S and T (both ways when directed), or their number.

    Weights are added in `dtype`, the matrix's own when None.
    """
    plus = monoid.plus if dtype is None else monoid.plus[dtype]
    edges = edge_boundary(G, S, T, is_weighted=is_weighted)
    if is_weighted:
        rv = edges.reduce_scalar(plus).get(0)
    else:
        rv = edges.nvals
    if G.is_directed():
        edges = edge_boundary(G, T, S, is_weighted=is_weighted)
        if is_weighted:
            rv += edges.reduce_scalar(plus).get(0)
        else:
            rv += edges.nvals
    return rv


def _number_of_edges(G):
    if G.is_directed():
        return G._A.nvals
    # an undirected edge is stored twice and a self-loop once
    return (G._A.nvals + G.get_property("diag").nvals) // 2


def volume(G, S, *, weighted=False, dtype=None):
    """The degrees (out-degrees when directed) of S's nodes; see `cut_size` on `dtype`."""
    plus = monoid.plus if dtype is None else monoid.plus[dtype]
    if weighted:
        # out-degrees, as NetworkX sums them on a directed graph
        degrees = (plus_first if dtype is None else plus_first[dtype])(G._A.T @ S)
    else:
        degrees = G.get_property("row_degrees+", mask=S.S)
    total = degrees.reduce(plus).get(0)
    if not G.is_directed() and G.get_property("has_self_edges"):
        # an undirected self-loop counts at both ends of its node, and is stored once
        diag = G.get_property("diag")
        loops = diag.dup(mask=S.S) if weighted else unary.one[int](diag).new(mask=S.S)
        total += loops.reduce(plus).get(0)
    return total


def normalized_cut_size(G, S, T=None, *, is_weighted=False):
    dtype = float_type(G._A)
    num_cut_edges = cut_size(G, S, T, is_weighted=is_weighted, dtype=dtype)
    volume_S = volume(G, S, weighted=is_weighted, dtype=dtype)
    volume_T = volume(G, T, weighted=is_weighted, dtype=dtype)
    return num_cut_edges * ((1 / volume_S) + (1 / volume_T))


def conductance(G, S, T=None, *, is_weighted=False):
    dtype = float_type(G._A)
    num_cut_edges = cut_size(G, S, T, is_weighted=is_weighted, dtype=dtype)
    volume_S = volume(G, S, weighted=is_weighted, dtype=dtype)
    volume_T = volume(G, T, weighted=is_weighted, dtype=dtype)
    return num_cut_edges / min(volume_S, volume_T)


def edge_expansion(G, S, T=None, *, is_weighted=False, s_size=None, t_size=None):
    """Cut size over the smaller set size.

    `s_size` and `t_size` default to the vectors' sizes; a caller's set may name nodes the
    graph does not have or name one twice, and NetworkX counts those.
    """
    num_cut_edges = cut_size(G, S, T, is_weighted=is_weighted, dtype=float_type(G._A))
    if s_size is None:
        s_size = S.nvals
    if t_size is None:
        t_size = S.size - S.nvals if T is None else T.nvals
    return num_cut_edges / min(s_size, t_size)


def mixing_expansion(G, S, T=None, *, is_weighted=False):
    num_cut_edges = cut_size(G, S, T, is_weighted=is_weighted, dtype=float_type(G._A))
    return num_cut_edges / (2 * _number_of_edges(G))  # a count even when weighted, as in NetworkX


def node_expansion(G, S, *, s_size=None):
    """Neighborhood size over the set size; see `edge_expansion` on `s_size`."""
    neighborhood = any_pair(S @ G._A)
    return neighborhood.nvals / (S.nvals if s_size is None else s_size)


def boundary_expansion(G, S, *, s_size=None):
    """Node boundary size over the set size; see `edge_expansion` on `s_size`."""
    result = node_boundary(G, S)
    return result.nvals / (S.nvals if s_size is None else s_size)
