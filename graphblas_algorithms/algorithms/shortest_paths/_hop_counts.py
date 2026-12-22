"""How many nodes lie each number of steps from every node, without holding a length per pair."""

import itertools

import graphblas as gb
import numpy as np
import scipy as sp
from graphblas import Matrix, monoid
from graphblas.semiring import bor_band

from .._bfs import _adjacency, walk_each

_ALL_BITS = np.uint64(2**64 - 1)
_MOST_WORDS = 32
_FEWEST_FOR_BITS = 16
_LENGTHS = 2**23  # to hold at once
_PATIENCE = 64  # levels before a walk that has found few nodes is given up
_NODES_PER_LEVEL = 1000  # that SciPy finds in the time of a level; measured
_CAN_COUNT_BITS = hasattr(np, "bitwise_count")  # new in NumPy 2.0


def equal_weight(G):
    """What every edge weighs if that is one positive finite number, or None.

    Then a length is that number times a number of steps. It is 1 on an unweighted graph.
    """
    if G._A.nvals == 0:
        return 1
    if not G.get_property("is_iso"):
        return None
    weight = G.get_property("iso_value").get()
    if isinstance(weight, bool):
        weight = int(weight)
    return weight if not isinstance(weight, complex) and 0 < weight < np.inf else None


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
    # Up to 64 MiB of bits, or of lengths.
    full = 64 * min(max(2**23 // max(n, 1), 1), _MOST_WORDS)
    rows = max(_LENGTHS // max(n, 1), 1)
    # Measured, a word of bits costs an eighth of a length if its kernel is compiled.
    words_per_entry = 8 if gb.ss.config["jit_c_control"] == "on" else 0.8
    # A walk from a few sources is faster with a row for each.
    use_bits = _CAN_COUNT_BITS and len(ids) >= _FEWEST_FOR_BITS
    # It gathers from the nodes a step before, so its matrix is the transpose.
    P = _with_diagonal(_adjacency(G, transpose=True)) if use_bits else None
    start = 0
    while start < len(ids):
        batch = ids[start : start + (full if use_bits else rows)]
        start += len(batch)
        depth = 0
        if use_bits:
            words = -(-len(batch) // 64)
            pairs = len(batch)
            for depth, where, counts in _bit_levels(P, batch):
                yield depth, where, counts
                pairs += int(counts.sum())
                # A level of bits costs its words for every edge, reached or not. The other
                # walks cost, in all, the edges of each node that a source reaches.
                use_bits = depth * n * words <= words_per_entry * pairs
                if depth >= _PATIENCE and not use_bits:
                    break
            else:
                continue
        # A batch of bits can have more sources than there is room for lengths.
        for i in range(0, len(batch), rows):
            yield from _beyond(depth, G, batch[i : i + rows])


def total_hops(G):
    """The number of steps between every ordered pair of nodes with a path, added up, as an int."""
    return sum(int((d * counts).sum()) for d, _, counts in hop_counts(G))


def _with_diagonal(A):
    """All bits set at `A`'s entries and on the diagonal."""
    P = Matrix("UINT64", A.nrows, A.ncols, name="steps")
    P(A.S) << _ALL_BITS
    P.setdiag(_ALL_BITS)
    return P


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
    levels on a road network. SciPy's cost is known before: it searches from each source alone. So
    walk until that much is spent, and then change: at worst that takes twice the better of the two.
    """
    n = len(G)
    can_change = G._A.nvals < 2**31
    most = max(_PATIENCE, len(ids) * n // _NODES_PER_LEVEL) if can_change else n
    D, _ = walk_each(G, ids, max_level=most)
    if D.reduce_scalar(monoid.max).get(0) < most:
        lengths = D.to_dense(0)
    else:
        indptr, indices, _ = G._A.to_csr()
        A = sp.sparse.csr_array(
            (np.ones(len(indices)), indices.astype(np.int32), indptr.astype(np.int32)), shape=(n, n)
        )
        lengths = sp.sparse.csgraph.dijkstra(A, indices=ids.astype(np.int32), unweighted=True)
        lengths[lengths == np.inf] = 0
    for row in lengths:
        where = np.flatnonzero(row > depth)
        if len(where) > 0:
            yield row[where].astype(np.int64), where, np.ones(len(where), np.int64)
