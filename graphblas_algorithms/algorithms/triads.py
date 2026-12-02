"""The triad census by masked products of the single and mutual arcs.

Each pair of nodes is joined by no arc, by a single arc or by a mutual pair of arcs. A triad
with three joined pairs is counted from the products of the single arcs `S` and the mutual
arcs `M`, masked by the arcs that close it; a triad with two joined pairs is a pair of arcs
at its middle node, counted from degrees, less the closed ones; a triad with one joined pair
is that pair and a node joined to neither end. Every count is an integer, so the census is
exact; NetworkX counts the same triads node by node (Batagelj and Mrvar's algorithm).
"""

import math

import numpy as np
from graphblas import binary, dtypes, monoid, unary
from graphblas.semiring import plus_pair

from graphblas_algorithms import DiGraph, Graph

__all__ = ["is_triad", "triadic_census"]

# NetworkX's order, which its census dict keeps.
TRIAD_NAMES = (
    "003",
    "012",
    "102",
    "021D",
    "021U",
    "021C",
    "111D",
    "111U",
    "030T",
    "030C",
    "201",
    "120D",
    "120U",
    "120C",
    "210",
    "300",
)


def is_triad(G):
    return (
        isinstance(G, (Graph, DiGraph))
        and G.is_directed()
        and G.order() == 3
        and not G.get_property("has_self_edges")
    )


def _total(X):
    """The sum of the entries of `X` or of an ewise expression, as a Python int."""
    if not hasattr(X, "reduce_scalar"):
        X = X.new()
    return int(X.reduce_scalar(monoid.plus[dtypes.INT64]).get(0))


def _sums(X, rows=True):
    reduced = X.reduce_rowwise(monoid.plus) if rows else X.reduce_columnwise(monoid.plus)
    return reduced.new().to_dense(fill_value=0, dtype=np.int64).astype(object)


def _census(B):
    """The census of the digraph whose arcs are the entries of `B`, which has no diagonal.

    `o`, `i` and `d` count each node's single arcs out and in and its mutual pairs, and `du`
    its neighbors; each is summed in Python ints.
    """
    n = B.nrows
    M = binary.pair[dtypes.INT64](B & B.T).new()  # each mutual pair twice, once each way
    S = unary.one[dtypes.INT64](B).new(mask=~M.S)  # each single arc once
    U = binary.pair[dtypes.INT64](B | B.T).new()  # each joined pair twice
    o, i, d, du = _sums(S), _sums(S, rows=False), _sums(M), _sums(U)

    # Triads with three joined pairs, named by their arcs (NetworkX's notation, with 1, 2
    # and 3 the three nodes).
    SS = plus_pair[dtypes.INT64](S @ S).new(mask=U.S)  # single paths a -> b -> c
    MM = plus_pair[dtypes.INT64](M @ M).new(mask=U.S)  # mutual paths a <-> b <-> c
    t030T = _total(binary.first(SS & S))  # a -> c closes the path a -> b -> c
    t030C = _total(binary.first(SS & S.T)) // 3  # c -> a closes it, at each of three arcs
    t120C = _total(binary.first(SS & M))  # 1 -> 2 -> 3, 1 <-> 3
    t120D = _total(plus_pair[dtypes.INT64](S.T @ S).new(mask=M.S)) // 2  # 1 <- 2 -> 3, 1 <-> 3
    t120U = _total(plus_pair[dtypes.INT64](S @ S.T).new(mask=M.S)) // 2  # 1 -> 2 <- 3, 1 <-> 3
    t210 = _total(binary.first(MM & S))  # 1 -> 2 <-> 3, 1 <-> 3
    t300 = _total(binary.first(MM & M)) // 6

    # Triads with two joined pairs: two arcs at the middle node, less those a third closes.
    # A closed triad holds one such pair of arcs at each of its nodes.
    out_out = sum(o * (o - 1)) // 2
    in_in = sum(i * (i - 1)) // 2
    in_out = sum(o * i)
    mutual_in = sum(d * i)
    mutual_out = sum(d * o)
    mutual_mutual = sum(d * (d - 1)) // 2
    census = {
        "021D": out_out - t030T - t120D,
        "021U": in_in - t030T - t120U,
        "021C": in_out - t030T - 3 * t030C - t120C,
        "111D": mutual_in - 2 * t120D - t120C - t210,
        "111U": mutual_out - 2 * t120U - t120C - t210,
        "201": mutual_mutual - t210 - 3 * t300,
        "030T": t030T,
        "030C": t030C,
        "120D": t120D,
        "120U": t120U,
        "120C": t120C,
        "210": t210,
        "300": t300,
    }

    # Triads with one joined pair: it, and a node joined to neither end, of which there are
    # n - du[a] - du[b] + (common neighbors of a and b).
    common = plus_pair[dtypes.INT64](U @ U).new(mask=U.S)
    census["012"] = n * S.nvals - sum(du * (o + i)) + _total(binary.first(common & S))
    census["102"] = (n * M.nvals + _total(binary.first(common & M))) // 2 - sum(du * d)
    census["003"] = math.comb(n, 3) - sum(census.values())
    return {name: int(census[name]) for name in TRIAD_NAMES}


def triadic_census(G, nodelist=None):
    """NetworkX's census of a directed `G`: self-loops are not counted.

    With `nodelist`, a list of distinct ids, count only the triads holding one of them: the
    census of `G` less that of the graph on the other nodes.
    """
    B = unary.one[dtypes.INT64](G.get_property("offdiag")).new()
    census = _census(B)
    if nodelist is None or len(nodelist) == len(G):
        return census
    chosen = np.zeros(len(G), bool)
    chosen[nodelist] = True
    others = np.flatnonzero(~chosen)
    without = _census(B[others, others].new())
    return {name: census[name] - without[name] for name in TRIAD_NAMES}
