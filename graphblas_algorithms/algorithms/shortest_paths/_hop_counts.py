"""How many nodes lie each number of steps from every node, without holding a length per pair."""

import itertools

import graphblas as gb
import numpy as np
import scipy as sp
from graphblas import Matrix, monoid
from graphblas.semiring import bor_band

from .._bfs import _adjacency, walk_each
from .._helpers import as_sparse
from ..components._labels import by_pieces, scipy_graph

_ALL_BITS = np.uint64(2**64 - 1)
_MOST_WORDS = 32
_FEWEST_FOR_BITS = 16
_LENGTHS = 2**23  # to hold at once
_TOGETHER = 2048  # sources to find the pieces of at a time
_PATIENCE = 64  # levels before a walk that has found few nodes is given up
_NODES_PER_LEVEL = 1000  # that SciPy finds in the time of a level; measured
_CAN_COUNT_BITS = hasattr(np, "bitwise_count")  # new in NumPy 2.0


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
    if isinstance(weight, bool):
        weight = int(weight)
    if isinstance(weight, complex) or not 0 < weight < np.inf:
        return None
    if A.nvals <= A.nrows and G.get_property("offdiag").nvals == 0:
        # No path takes a self-loop, and the type of the lengths need not hold its weight
        return 1
    return weight


def hop_counts(G, sources=None):
    """Yield `(d, where, counts)`: how many of the sources are `d` steps from each node, `d` >= 1.

    `where` indexes an array with a value per node, and names no node twice: `total[where] +=
    counts` adds to the nodes that have a count. `d` is a number, or an array with one for each of
    `where`, so `d * counts` is right either way. `sources` is an array of distinct ids, None for
    every node. They are walked from in batches, and each batch starts again from `d = 1`, so the
    counts for one `d` are to be added up.
    """
    n = len(G)
    ids = np.arange(n, dtype=np.uint64) if sources is None else sources
    if len(ids) < _FEWEST_FOR_BITS:
        # A row for each source is faster, and most graphs are not deep, so this is often all.
        D, _ = walk_each(G, ids, max_level=_PATIENCE)
        yield from _by_source(D.to_dense(0), 0)
        if len(ids) > 0 and D.reduce_scalar(monoid.max).get(0) == _PATIENCE:
            yield from _beyond(_PATIENCE, G, ids)
        return
    if not _CAN_COUNT_BITS:
        yield from _beyond(0, G, ids)
        return
    # Up to 64 MiB of bits.
    size = 64 * min(max(2**23 // n, 1), _MOST_WORDS)
    # Measured, a word of bits costs an eighth of a length if its kernel is compiled.
    words_per_entry = 8 if gb.ss.config["jit_c_control"] == "on" else 0.8
    # The walk gathers from the nodes a step before, so its matrix is the transpose.
    P = _with_diagonal(_adjacency(G, transpose=True))
    for start in range(0, len(ids), size):
        batch = ids[start : start + size]
        words = -(-len(batch) // 64)
        pairs = len(batch)
        is_cheap = True
        for depth, where, counts in _bit_levels(P, batch):
            yield depth, where, counts
            pairs += int(counts.sum())
            # A level of bits costs its words for every edge, reached or not. The other walks
            # cost, in all, the edges of each node that a source reaches.
            is_cheap = depth * n * words <= words_per_entry * pairs
            if depth >= _PATIENCE and not is_cheap:
                yield from _beyond(depth, G, batch)
                break
        if not is_cheap:
            yield from _beyond(0, G, ids[start + size :])
            return


def total_hops(G):
    """The number of steps between every ordered pair of nodes with a path, added up, as an int."""
    return sum(int((d * counts).sum()) for d, _, counts in hop_counts(G))


def _with_diagonal(A):
    """All bits set at `A`'s entries and on the diagonal."""
    P = Matrix("UINT64", A.nrows, A.ncols, name="steps")
    P(A.S) << _ALL_BITS
    P.setdiag(_ALL_BITS)
    return as_sparse(P)


def _bit_levels(P, ids):
    """The levels of a walk from all of `ids`, a bit for each source at each node.

    A node has a source's bit once the source reaches it. The diagonal of `P` keeps the bits a
    node has, so a step is one product and a level is the bits that it adds.
    """
    n = P.nrows
    i = np.arange(len(ids))
    bits = np.zeros((n, -(-len(ids) // 64)), np.uint64)
    bits[ids, i // 64] = np.uint64(1) << (i % 64).astype(np.uint64)
    before = np.zeros(n, np.int64)
    before[ids] = 1
    reached = Matrix.from_dense(bits)
    step = bor_band["UINT64"]
    for depth in itertools.count(1):
        reached = step(P @ reached).new()
        now = np.bitwise_count(reached.to_dense()).sum(axis=1, dtype=np.int64)
        counts = now - before
        if not counts.any():
            return
        yield depth, slice(None), counts
        before = now


def _beyond(depth, G, ids):
    """What `hop_counts` yields past `depth` steps from `ids`, a source at a time.

    A level of the walk costs its calls to GraphBLAS however few nodes it has, and there are many
    levels on a road network. SciPy's cost is roughly known before: it searches from each source
    alone. So walk until about that much is spent, and then change. The other sources of the same
    piece then go to SciPy at once: a graph that is deep from one node is at least half as deep from
    every other, if it is undirected.
    """
    # The lengths from a source cost every node, reached or not.
    for H, keep, _, sources in by_pieces(G, ids, _TOGETHER):
        n = len(H)
        can_change = H._A.nvals < 2**31
        size = max(_LENGTHS // n, 1)
        graph = None  # for SciPy, once the walk is given up
        for start in range(0, len(sources), size):
            batch = sources[start : start + size]
            if graph is None:
                most = max(_PATIENCE, len(batch) * n // _NODES_PER_LEVEL) if can_change else n
                D, _ = walk_each(H, batch, max_level=most)
                if D.reduce_scalar(monoid.max).get(0) < most:
                    lengths = D.to_dense(0)
                else:
                    indptr, indices, _ = H._A.to_csr()
                    graph = scipy_graph(indptr, indices)
            if graph is not None:
                lengths = sp.sparse.csgraph.dijkstra(
                    graph, indices=batch.astype(np.int32), unweighted=True
                )
                lengths[lengths == np.inf] = 0
            for d, where, counts in _by_source(lengths, depth):
                yield d, keep[where], counts


def _by_source(lengths, depth):
    """What `hop_counts` yields for these lengths, a row for each source, past `depth`."""
    for row in lengths:
        where = np.flatnonzero(row > depth)
        if len(where) > 0:
            yield row[where].astype(np.int64), where, np.ones(len(where), np.int64)
