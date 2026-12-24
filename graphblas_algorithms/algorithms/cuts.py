from operator import index

from graphblas import binary, monoid, unary
from graphblas.semiring import any_pair, plus_first, plus_pair

from ._helpers import (
    as_graph,
    as_set,
    axb_options,
    check_real,
    checked_sum_type,
    float_type,
    no_negative_weights,
)
from .boundary import node_boundary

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


def cut_size(G, S, T=None, *, weighted=False):
    """The weight of the edges between sets S and T (both ways when directed), or their number.

    A set is a Vector with an entry for each of its nodes; in a BOOL Vector, False means not in the
    set. Group `k` of a Vector `labels` is `(labels == k).new()`; `labels` itself is every node. T
    is by default every node not in S. Raises OverflowError if a sum of integer weights could reach
    2**63.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.
    """
    G = as_graph(G)
    return _cut_size(G, S, T, checked_sum_type(G, "sum") if weighted else None)


def _cut_size(G, S, T, dtype):
    """`cut_size`, with the weights added in `dtype`, or the edges counted if it is None."""
    S, T = as_set(G, S), as_set(G, T, "T")
    if T is None:
        T = (~S.S).new()
    semiring = plus_pair if dtype is None else plus_first[dtype]

    def total(A, rows, columns):
        sums = semiring(A @ columns).new(mask=rows.S, **axb_options(rows.S, "dot"))
        return sums.reduce().get(0)

    A = G._A
    rv = total(A, S, T)
    if G.is_directed():
        rv += total(A, T, S)
    both = binary.pair(S & T).new()
    if both.nvals:
        if G.is_directed():
            # As in NetworkX, an edge from a node in both sets to a node in one counts twice
            rv += total(A, both, S.dup(mask=~T.S)) + total(A, both, T.dup(mask=~S.S))
        else:
            # An edge with both ends in both sets was found from each end
            rv -= total(G.get_property("L-"), both, both)
    return rv


def volume(G, S, *, weighted=False):
    """The sum of the degrees (out-degrees when directed) of the nodes in a set.

    A set is a Vector with an entry for each of its nodes; in a BOOL Vector, False means not in the
    set. Group `k` of a Vector `labels` is `(labels == k).new()`; `labels` itself is every node.
    Raises OverflowError if a sum of integer weights could reach 2**63.
    """
    G = as_graph(G)
    return _volume(G, _ones(G, S), weighted=weighted)


def _ones(G, S, name="S"):
    """The set `S` as `_volume` takes it, each node counted once."""
    return None if S is None else unary.one[int](as_set(G, S, name)).new()


def _volume(G, S, *, weighted=False, dtype=None):
    """`volume`, with each node counted S's value times.

    The bound on the sum counts each weight S's greatest value times.
    """
    if weighted and dtype is None:
        dtype = checked_sum_type(G, "sum", count=int(S.reduce(monoid.max).get(1)))
    plus = monoid.plus if dtype is None else monoid.plus[dtype]
    times = binary.times if dtype is None else binary.times[dtype]
    if weighted and dtype != G._A.dtype:
        degrees = G._A.reduce_rowwise(plus).new()
    else:
        degrees = G.get_property("plus_rowwise+" if weighted else "row_degrees+")
    total = degrees.ewise_mult(S, times).reduce(plus).get(0)
    if not G.is_directed() and G.get_property("has_self_edges"):
        # an undirected self-loop counts at both ends of its node, and is stored once
        diag = G.get_property("diag")
        loops = diag if weighted else unary.one[int](diag)
        total += loops.ewise_mult(S, times).reduce(plus).get(0)
    return total


def _cut_and_volumes(G, S, T, weighted):
    """The `cut_size` of S and T and the `_volume` of each, as floats if weighted."""
    if T is None:
        T = (~S.S).new()
    dtype = float_type(G._A) if weighted else None
    return (
        _cut_size(G, S, T, dtype),
        _volume(G, S, weighted=weighted, dtype=dtype),
        _volume(G, T, weighted=weighted, dtype=dtype),
    )


_NO_OTHER_SIDE = (
    "`S` has every node, so there is no other side. If `S` holds the labels of groups, group `k` "
    "is `(S == k).new()`"
)


def _no_volume(S, T, volume_S):
    """Why one side of a cut has volume 0."""
    if T is None and S.nvals == S.size:
        return _NO_OTHER_SIDE
    side = "in `S`" if volume_S == 0 else "not in `S`" if T is None else "in `T`"
    return f"The degrees of the nodes {side} add up to 0"


@no_negative_weights
def normalized_cut_size(G, S, T=None, *, weighted=False):
    """The size of a cut relative to both its sides: `cut / volume(S) + cut / volume(T)`.

    `cut` is the `cut_size` of `S` and `T`. A set is a Vector with an entry for each of its nodes;
    in a BOOL Vector, False means not in the set. `T` is by default every node not in `S`. With
    `weighted`, the cut and the volumes add weights instead of counting edges, and ValueError is
    raised if a weight is negative. Raises ZeroDivisionError if a volume is 0.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.
    """
    G = as_graph(G)
    S, T = _ones(G, S), _ones(G, T, "T")
    cut, volume_S, volume_T = _cut_and_volumes(G, S, T, weighted)
    try:
        return cut * (1 / volume_S + 1 / volume_T)
    except ZeroDivisionError:
        raise ZeroDivisionError(_no_volume(S, T, volume_S)) from None


@no_negative_weights
def conductance(G, S, T=None, *, weighted=False):
    """The size of a cut relative to its smaller side: `cut / min(volume(S), volume(T))`.

    It is low if both sets have many edges and few of those are between them. `cut` is the
    `cut_size` of `S` and `T`. A set is a Vector with an entry for each of its nodes; in a BOOL
    Vector, False means not in the set. `T` is by default every node not in `S`. With `weighted`,
    the cut and the volumes add weights instead of counting edges, and ValueError is raised if a
    weight is negative. Raises ZeroDivisionError if a volume is 0.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.
    """
    G = as_graph(G)
    if weighted:
        check_real(G._A, "The edge weights")
    S, T = _ones(G, S), _ones(G, T, "T")
    cut, volume_S, volume_T = _cut_and_volumes(G, S, T, weighted)
    try:
        return cut / min(volume_S, volume_T)
    except ZeroDivisionError:
        raise ZeroDivisionError(_no_volume(S, T, volume_S)) from None


def edge_expansion(G, S, T=None, *, weighted=False, s_size=None, t_size=None):
    """The size of a cut relative to the number of nodes on its smaller side.

    That is the `cut_size` of `S` and `T`, with weights if `weighted`, over the size of the smaller.
    A set is a Vector with an entry for each of its nodes; in a BOOL Vector, False means not in the
    set. `T` is by default every node not in `S`. `s_size` and `t_size` default to the sizes of the
    sets; a caller's set may name nodes the graph does not have or name one twice, and NetworkX
    counts those.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.
    """
    G = as_graph(G)
    S, T = as_set(G, S), as_set(G, T, "T")
    num_cut_edges = _cut_size(G, S, T, float_type(G._A) if weighted else None)
    if s_size is None:
        s_size = S.nvals
    if t_size is None:
        t_size = S.size - S.nvals if T is None else T.nvals
        if t_size == 0 < S.size and T is None:
            raise ZeroDivisionError(_NO_OTHER_SIDE)
    return num_cut_edges / min(index(s_size), index(t_size))


def mixing_expansion(G, S, T=None, *, weighted=False):
    """The size of a cut relative to the whole graph: `cut / (2 * number of edges)`.

    `cut` is the `cut_size` of `S` and `T`. A set is a Vector with an entry for each of its nodes;
    in a BOOL Vector, False means not in the set. `T` is by default every node not in `S`. With
    `weighted` the cut adds weights, but the edges are still counted. Raises ZeroDivisionError if
    the graph has no edges.
    """
    G = as_graph(G)
    num_cut_edges = _cut_size(G, S, T, float_type(G._A) if weighted else None)
    return num_cut_edges / (2 * G.number_of_edges())  # a count even when weighted, as in NetworkX


def node_expansion(G, S, *, s_size=None):
    """The number of nodes that a set has edges to, inside it or outside, over its size.

    A set is a Vector with an entry for each of its nodes; in a BOOL Vector, False means not in the
    set. See `edge_expansion` on `s_size`.
    """
    G = as_graph(G)
    S = as_set(G, S)
    neighborhood = any_pair(S @ G._A)
    return neighborhood.nvals / (S.nvals if s_size is None else index(s_size))


def boundary_expansion(G, S, *, s_size=None):
    """The number of nodes in the `node_boundary` of a set, over its size.

    A set is a Vector with an entry for each of its nodes; in a BOOL Vector, False means not in the
    set. See `edge_expansion` on `s_size`.
    """
    G = as_graph(G)
    S = as_set(G, S)
    result = node_boundary(G, S)
    return result.nvals / (S.nvals if s_size is None else index(s_size))
