import numpy as np
from graphblas import Vector, binary, monoid, select
from graphblas.dtypes import FP64, INT64
from graphblas.semiring import plus_first, plus_pair, plus_second

from .._helpers import as_graph, as_undirected_graph, axb_options
from ..cluster import _offdiag_transpose, total_triangles
from ..exceptions import NotBipartite
from .basic import is_bipartite

__all__ = ["butterflies", "latapy_clustering", "robins_alexander_clustering"]

# How many paths of two edges to count at once, which bounds the memory
_BLOCK_SIZE = 2**23


def _blocks(sizes):
    """Split the rows into slices whose `sizes` add up to about `_BLOCK_SIZE` each."""
    ends = np.cumsum(sizes)
    start = 0
    while start < len(ends):
        limit = _BLOCK_SIZE + (ends[start - 1] if start else 0)
        stop = max(start + 1, int(np.searchsorted(ends, limit, side="right")))
        yield slice(start, stop)
        start = stop


def _wedges(G):
    """Count the paths u-v-w for each pair (u, w) such that u has the highest degree of the three.

    A four-cycle has one highest node u and one node w opposite it, so the pairs of v count each
    cycle once. A hub is then the middle of few paths, which is what makes this fast.

    Yields `(u, order, B, L, W)` for blocks of the nodes u. The rest is numbered by degree, with
    `order` the nodes in that order: `B` is the whole adjacency matrix, `L` has the edges u-v of
    the block, and `W[u, w]` is the number of v if there are two or more.
    """
    A, degrees = G.get_properties("offdiag degrees-")
    degrees = degrees.to_dense(0)
    order = np.argsort(degrees, kind="stable")
    B = A[order, order].new(name="B")
    lower = select.tril(B, -1).new(name="lower")
    n_paths = plus_second[INT64](lower @ Vector.from_dense(degrees[order])).new()
    for rows in _blocks(n_paths.to_dense(0)):
        L = lower[rows, :].new(name="L")
        W = plus_pair(L @ B).new(name="W")
        W << select.tril(W, rows.start - 1)
        W << select.valuegt(W, 1)
        yield order[rows], order, B, L, W


def butterflies(G):
    """The number of four-cycles through each node of an undirected graph.

    A self-loop is not part of any cycle.
    """
    G = as_undirected_graph(G)
    result = np.zeros(len(G), np.int64)
    for u, order, B, L, W in _wedges(G):
        # k paths from u to w make k * (k - 1) / 2 cycles, and each middle node is in k - 1
        less_one = binary.minus(W, 1).new()
        cycles = binary.times(W & less_one).new()
        cycles << binary.cdiv(cycles, 2)  # `floordiv` is compiled on first use
        middle = plus_first[INT64](less_one @ B).new(mask=L.S, **axb_options(L.S))
        result[u] += cycles.reduce_rowwise().new().to_dense(0)
        result[order] += cycles.reduce_columnwise().new().to_dense(0)
        result[order] += middle.reduce_columnwise().new().to_dense(0)
    return Vector.from_dense(result, name="butterflies")


def robins_alexander_clustering(G):
    """The share of the paths of three edges that a fourth edge closes, in an undirected graph.

    It is 0 if there are no such paths. Self-loops are ignored.
    """
    G = as_undirected_graph(G)
    A, degrees = G.get_properties("offdiag degrees-")
    # The middle edge u-v has d(u) - 1 edges at one end and d(v) - 1 at the other. They meet, and
    # so make no path, once for each triangle the edge is in. Each path is counted twice here.
    less_one = degrees.to_dense(0) - 1.0
    ends = plus_second[FP64](A @ Vector.from_dense(less_one)).new().to_dense(0)
    n_paths = float(less_one @ ends - 6 * total_triangles(G)) / 2
    if n_paths == 0:
        return 0.0
    n_cycles = 0
    for *_, W in _wedges(G):
        n_cycles += binary.times(W & (W - 1)).reduce_scalar(monoid.plus).new().get(0) // 2
    return 4 * n_cycles / n_paths


def _shared_neighbors(G, node_ids, *, near=False):
    """Count the neighbors that each of the nodes shares with every node, itself included.

    Yields `(ids, rows, cols, counts)` for blocks of the nodes, where `ids[rows]` and `cols` are
    the pairs of nodes with a neighbor in common. With `near` they are the pairs that are two
    steps apart, which is the same unless the graph is directed; a count can then be 0. The
    neighbors in a directed graph are the successors.
    """
    A, AT = G.get_property("offdiag"), _offdiag_transpose(G)
    near = near and G.is_directed()
    degrees = G.get_property("total_degrees-" if near else "column_degrees-")
    n_paths = plus_second[INT64](A @ degrees).new().to_dense(0)
    for block in _blocks(n_paths[node_ids]):
        ids = node_ids[block]
        neighbors = A[ids, :].new()
        if near:
            pairs = plus_pair(neighbors @ A).new()
            shared = plus_pair(neighbors @ AT).new(mask=pairs.S, **axb_options(pairs.S))
            pairs(pairs.S) << 0
            pairs(binary.plus) << shared
        else:
            pairs = plus_pair(neighbors @ AT).new()
        rows, cols, counts = pairs.to_coo()
        yield ids, rows.astype(np.int64), cols, counts


def latapy_clustering(G, nodes=None, *, mode="dot"):
    """How much the neighbors of a node in a bipartite graph overlap with those of other nodes.

    The mean over the nodes two steps away: the number of neighbors in common over the number in
    the union ("dot"), or over the smaller ("min") or larger ("max") of the two degrees. It is 0 if
    there are no such nodes. `nodes`, a list of labels or a Vector, says which nodes to look at, by
    default all; the others have no value. In a directed graph the neighbors are the successors, and
    "min" raises ZeroDivisionError if a node two steps away has none.
    """
    G = as_graph(G)
    if not is_bipartite(G):
        raise NotBipartite("Graph is not bipartite")
    if mode not in {"dot", "min", "max"}:
        raise ValueError(f'`mode` must be "dot", "min" or "max", not {mode!r}')
    node_ids = np.arange(len(G)) if nodes is None else np.unique(G.list_to_ids(nodes))
    node_ids = node_ids.astype(np.int64)
    degrees = G.get_property("degrees-").to_dense(0)
    result = [np.empty(0)]
    for ids, rows, cols, common in _shared_neighbors(G, node_ids, near=True):
        other = ids[rows] != cols
        rows, cols, common = rows[other], cols[other], common[other]
        d1, d2 = degrees[ids[rows]], degrees[cols]
        if mode == "dot":
            sizes = d1 + d2 - common
        else:
            sizes = np.minimum(d1, d2) if mode == "min" else np.maximum(d1, d2)
            if not sizes.all():
                raise ZeroDivisionError("a node two steps away has no successors")
        total = np.bincount(rows, common / sizes, minlength=ids.size)
        result.append(total / np.maximum(np.bincount(rows, minlength=ids.size), 1))
    return Vector.from_coo(node_ids, np.concatenate(result), size=len(G), name="latapy_clustering")
