"""Four-cycles ("butterflies") and three-paths, for Robins and Alexander's clustering.

Neither needs the bipartition: NetworkX counts every four-cycle and every path of three edges
whose ends differ, so these do too, and a graph that is not bipartite gets NetworkX's numbers.
The graph must have no self-loops, which NetworkX's loops read as neighbors.
"""

import numpy as np
from graphblas import Matrix, Vector, monoid, select
from graphblas.dtypes import INT64
from graphblas.semiring import plus_pair, plus_second, plus_times

from ..cluster import total_triangles

__all__ = ["butterflies", "robins_alexander_clustering"]

# Counts are added in int64. A node's four-cycles number at most half the square of its walks
# of two steps (`_walks`), so while those halves sum to less than this, no count overflows.
_COUNT_LIMIT = 2**62

# The wedges that one block of rows may walk (`_wedge_blocks`), which bounds the entries of
# its products: a dense graph's would otherwise hold a row for every node at once.
_BLOCK_WEDGES = 2**23


def _degrees(G):
    return G.get_property("degrees-").to_dense(fill_value=0, dtype=np.int64)


def _walks(G, degrees):
    """Each node's walks of two steps that end at another node.

    That is the sum of its neighbors' degrees, less one each.
    """
    less_one = Vector.from_dense(degrees - 1)
    return plus_second[INT64](G._A @ less_one).new().to_dense(fill_value=0, dtype=np.int64)


def _check_counts(degrees, walks):
    """Raise OverflowError unless every count fits in int64, as NetworkX's Python ints do."""
    cycles = float(np.dot(walks.astype(np.float64), walks)) / 2
    paths = float(np.dot((degrees - 1).astype(np.float64), walks))
    if cycles >= _COUNT_LIMIT or paths >= _COUNT_LIMIT:
        raise OverflowError(
            "the four-cycles or three-paths here could number 2**62 (a bound from each node's "
            "walks of two steps), too near 2**63 for the 64-bit integers they are added in; "
            "NetworkX counts with Python integers. Call with backend='networkx'."
        )


def _ranked(G, degrees):
    """The adjacency with the nodes numbered by degree, lowest first.

    Returns `(ids, B, L)`: `ids` holds the id of each new number, `B` is the adjacency so
    numbered, and `L` its edges `u - v` with `v` below `u`.
    """
    n = len(G)
    ids = np.argsort(degrees, kind="stable")
    rank = np.empty(n, np.int64)
    rank[ids] = np.arange(n)
    rows, cols, _ = G._A.to_coo(values=False)
    B = Matrix.from_coo(rank[rows], rank[cols], True, nrows=n, ncols=n)
    return ids, B, select.tril(B, -1).new()


def _wedge_blocks(B, L, ranked_degrees):
    """Yield `(start, Lb, W)` over blocks of rows from `start`, with `Lb` those rows of `L`.

    `W[i, w]`, for `w` below `u = start + i`, counts the wedges `u - v - w` with `v` below `u`.
    A four-cycle has one node `u` above its other three and one node `w` opposite `u`, and its
    other two nodes are middles of such wedges, so the `k` wedges from `u` to `w` close C(k, 2)
    cycles, each counted once. A hub is never the middle of a wedge from a node of lower degree,
    so its neighbors are not walked once for each of them: NetworkX's ordering too. A block
    walks about `_BLOCK_WEDGES` wedges, or one row, so a dense graph's products stay small.
    """
    n = B.nrows
    walked = plus_second[INT64](L @ Vector.from_dense(ranked_degrees)).new()
    reach = np.cumsum(walked.to_dense(fill_value=0, dtype=np.int64))
    start = 0
    while start < n:
        before = reach[start - 1] if start else 0
        end = int(np.searchsorted(reach, before + _BLOCK_WEDGES, side="right"))
        end = min(max(end, start + 1), n)
        Lb = L[start:end, :].new()
        W = select.tril(plus_pair[INT64](Lb @ B).new(), start - 1).new()
        yield start, Lb, W
        start = end


def _sums(reduction):
    return reduction.new().to_dense(fill_value=0, dtype=np.int64)


def butterflies(G):
    """The four-cycles through each node, an int64 array by node id."""
    n = len(G)
    degrees = _degrees(G)
    if G._A.nvals == 0:
        return np.zeros(n, np.int64)
    _check_counts(degrees, _walks(G, degrees))
    ids, B, L = _ranked(G, degrees)
    by_rank = np.zeros(n, np.int64)
    for start, Lb, W in _wedge_blocks(B, L, degrees[ids]):
        size = W.nrows
        rows, cols, counts = W.to_coo()
        pairs = Matrix.from_coo(
            rows, cols, counts * (counts - 1) // 2, dtype=INT64, nrows=size, ncols=n
        )
        # A middle of one of the `k` wedges from `u` to `w` is in `k - 1` of their cycles, one
        # with each other middle: `X[u, v]` adds those over the `w` that `v` reaches from `u`.
        more = counts > 1
        less_one = Matrix.from_coo(
            rows[more], cols[more], counts[more] - 1, dtype=INT64, nrows=size, ncols=n
        )
        X = plus_times[INT64](less_one @ B).new(mask=Lb.S)
        by_rank[start : start + size] += _sums(pairs.reduce_rowwise(monoid.plus))
        by_rank += _sums(pairs.reduce_columnwise(monoid.plus))
        by_rank += _sums(X.reduce_columnwise(monoid.plus))
    result = np.empty(n, np.int64)
    result[ids] = by_rank
    return result


def robins_alexander_clustering(G):
    """Four times the four-cycles over the paths of three edges whose ends differ.

    Divided as NetworkX divides, so its float to the bit; the integer 0 below four nodes or three
    edges, or without such paths, as NetworkX returns it.
    """
    if len(G) < 4 or G._A.nvals < 6:  # each edge is held both ways
        return 0
    degrees = _degrees(G)
    walks = _walks(G, degrees)
    _check_counts(degrees, walks)
    # Over each edge `u - w` as the middle, taken both ways as NetworkX takes it: a neighbor of
    # `u` but `w` times a neighbor of `w` but `u`, less the pairs that are one node, which make
    # a triangle; each triangle is met at its three edges, both ways.
    paths = int(np.dot(degrees - 1, walks)) - 6 * int(total_triangles(G))
    L_3 = paths / 2
    if L_3 == 0:
        return 0
    ids, B, L = _ranked(G, degrees)
    four_cycles = 0
    for _, _, W in _wedge_blocks(B, L, degrees[ids]):
        counts = W.to_coo(rows=False, columns=False)[2]
        four_cycles += int((counts * (counts - 1) // 2).sum())
    return 4 * four_cycles / L_3
