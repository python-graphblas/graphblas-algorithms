import math

import numpy as np
from graphblas import binary, dtypes, monoid, unary
from graphblas.semiring import plus_pair, plus_times

from ._helpers import as_graph, as_sparse, axb_options, new_sparse

__all__ = ["is_triad", "triadic_census"]


def is_triad(G):
    """Whether `G` is a directed graph of three nodes without self-loops, whatever its edges."""
    G = as_graph(G)
    return G.is_directed() and len(G) == 3 and not G.get_property("has_self_edges")


def _census(A):
    """The triadic census of the digraph with the edges in `A`, which has no self-loops."""
    n = A.nrows
    # The mutual pairs, each in both directions, and the edges that go one way only
    M = new_sparse(binary.pair[dtypes.INT64](A & A.T))
    S = as_sparse(unary.one[dtypes.INT64](A).new(mask=~M.S))

    def closed(X, Y, Z):
        """How many entries of X and Y make a path from the row to the column of an entry of Z."""
        paths = plus_pair[dtypes.INT64](X @ Y).new(mask=Z.S, **axb_options(Z.S))
        return paths.reduce_scalar(monoid.plus).get(0)

    # Triads in which every two nodes are joined
    t030T = closed(S, S, S)
    t030C = closed(S.T, S.T, S) // 3
    t120D = closed(S.T, S, M) // 2
    t120U = closed(S, S.T, M) // 2
    t120C = closed(S, S, M)
    t210 = closed(M, M, S)
    t300 = closed(M, M, M) // 6

    # Triads with two joined pairs. Count the ways to choose two pairs at a node, and subtract those
    # in the triads above. A node has `o` edges out, `i` edges in, and `m` mutual pairs.
    o = S.reduce_rowwise(monoid.plus).new()
    i = S.reduce_columnwise(monoid.plus).new()
    m = M.reduce_rowwise(monoid.plus).new()

    def dot(u, v):
        return plus_times(u @ v).get(0)

    t021D = (dot(o, o) - S.nvals) // 2 - t030T - t120D
    t021U = (dot(i, i) - S.nvals) // 2 - t030T - t120U
    t021C = dot(o, i) - t030T - 3 * t030C - t120C
    t111D = dot(m, i) - 2 * t120D - t120C - t210
    t111U = dot(m, o) - 2 * t120U - t120C - t210
    t201 = (dot(m, m) - M.nvals) // 2 - t210 - 3 * t300

    # Triads with one joined pair. Each pair is in `n - 2` triads; subtract those counted above, as
    # often as they have such a pair.
    t012 = S.nvals * (n - 2) - (
        2 * (t021D + t021U + t021C)
        + t111D
        + t111U
        + 3 * (t030T + t030C)
        + 2 * (t120D + t120U + t120C)
        + t210
    )
    t102 = M.nvals // 2 * (n - 2) - (
        t111D + t111U + 2 * t201 + t120D + t120U + t120C + 2 * t210 + 3 * t300
    )
    census = {
        "003": 0,
        "012": t012,
        "102": t102,
        "021D": t021D,
        "021U": t021U,
        "021C": t021C,
        "111D": t111D,
        "111U": t111U,
        "030T": t030T,
        "030C": t030C,
        "201": t201,
        "120D": t120D,
        "120U": t120U,
        "120C": t120C,
        "210": t210,
        "300": t300,
    }
    census["003"] = math.comb(n, 3) - sum(census.values())
    return census


def triadic_census(G, nodes=None):
    """How many sets of three nodes of a directed graph have each of the 16 possible patterns.

    Returns a dict from each pattern's usual name to its count. A name such as "120C" gives the
    number of mutual, one-way and absent pairs, then a letter if several patterns have those
    numbers. Self-loops are ignored, and an undirected edge is a mutual pair. With `nodes`, count
    only the sets that have one of them.
    """
    G = as_graph(G)
    A = G.get_property("offdiag")
    census = _census(A)
    if nodes is not None:
        others = np.setdiff1d(np.arange(len(G)), G.list_to_ids(nodes))
        rest = _census(A[others, others].new())
        census = {name: count - rest[name] for name, count in census.items()}
    return census
