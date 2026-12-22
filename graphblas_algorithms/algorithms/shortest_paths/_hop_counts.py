"""How many nodes lie each number of steps from every node, without holding a length per pair."""

import itertools

import graphblas as gb
import numpy as np
from graphblas import Matrix, agg, replace
from graphblas.semiring import any_pair, bor_band

from .._bfs import _adjacency, _visited

_ALL_BITS = np.uint64(2**64 - 1)
_MOST_WORDS = 32
_FEWEST_FOR_BITS = 16
_FRONTIER_SLOTS = 2**26  # pairs of a source and a node, seen or not
_PATIENCE = 64  # levels before a bit walk that has found few nodes is given up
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


def hop_counts(G, sources=None, *, reverse=False):
    """Yield `(d, where, counts)`: how many of the sources are `d` steps from each node, `d` >= 1.

    `where` indexes an array with a value per node, and names no node twice: `total[where] +=
    counts` adds to the nodes that have a count. The steps go from a source to the node, or with
    `reverse` from the node to a source. `sources` is an array of distinct ids, None for every
    node. They are walked from in batches, and each batch starts again from `d = 1`, so the
    counts for one `d` are to be added up.
    """
    n = len(G)
    ids = np.arange(n, dtype=np.uint64) if sources is None else sources
    # A walk gathers from the nodes a step before, so its matrix is the transpose.
    A = _adjacency(G, transpose=not reverse)
    # Up to 64 MiB of bits, and of what the frontier walk has seen.
    full = 64 * min(max(2**23 // max(n, 1), 1), _MOST_WORDS)
    rows = max(_FRONTIER_SLOTS // max(n, 1), 64)
    # Measured, a word of bits costs an eighth of an entry of a frontier if its kernel is compiled.
    words_per_entry = 8 if gb.ss.config["jit_c_control"] == "on" else 0.8
    # A walk from a few sources is faster with a row for each.
    use_bits = _CAN_COUNT_BITS and len(ids) >= _FEWEST_FOR_BITS
    P = _with_diagonal(A) if use_bits else None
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
                # A level of the bit walk costs its words for every edge, reached or not. The
                # frontier walk costs, in all, the edges of each node that a source reaches.
                use_bits = depth * n * words <= words_per_entry * pairs
                if depth >= _PATIENCE and not use_bits:
                    break
            else:
                continue
        # A batch of bits can hold more sources than fit in one frontier.
        for i in range(0, len(batch), rows):
            for d, where, counts in _frontier_levels(_adjacency(G, reverse), batch[i : i + rows]):
                if d > depth:
                    yield d, where, counts


def total_hops(G):
    """The number of steps between every ordered pair of nodes with a path, added up, as an int."""
    return sum(d * int(counts.sum()) for d, _, counts in hop_counts(G))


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


def _frontier_levels(A, ids):
    """The levels of a walk from all of `ids`, a row for each source, along `A`'s edges."""
    n = A.nrows
    frontier = Matrix.from_coo(np.arange(len(ids)), ids, True, nrows=len(ids), ncols=n)
    seen = _visited(frontier.dup(name="seen"))
    any_pair_bool = any_pair[bool]
    for depth in itertools.count(1):
        frontier(~seen.S, replace) << any_pair_bool(frontier @ A)
        if frontier.nvals == 0:
            return
        seen(frontier.S) << True
        if frontier.nvals < n // 64:  # a reduction takes longer than this on a small frontier
            yield depth, *np.unique(frontier.to_coo(values=False)[1], return_counts=True)
        else:
            yield depth, *frontier.reduce_columnwise(agg.count).new().to_coo()
