"""How many nodes lie each number of steps from every node, without holding a length per pair."""

import itertools

import graphblas as gb
import numpy as np
from graphblas import Matrix, agg, replace
from graphblas.semiring import any_pair, bor_band

from .._bfs import _adjacency, _visited

_ALL_BITS = np.uint64(2**64 - 1)
_MOST_WORDS = 32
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
    """Yield `(d, counts)`: `counts[v]` of the sources are `d` steps from node `v`, `d` >= 1.

    The steps go from a source to `v`, or with `reverse` from `v` to a source. `sources` is an
    array of distinct ids, None for every node. They are walked from in batches, and each batch
    starts again from `d = 1`, so the counts for one `d` are to be added up.
    """
    n = len(G)
    ids = np.arange(n, dtype=np.uint64) if sources is None else sources
    # A walk gathers from the nodes a step before, so its matrix is the transpose.
    A = _adjacency(G, transpose=not reverse)
    # Up to 64 MiB of bits, and of what the frontier walk has seen.
    full = 64 * min(max(2**23 // max(n, 1), 1), _MOST_WORDS)
    rows = max(2**26 // max(n, 1), 64)
    # Measured, a word of bits costs an eighth of an entry of a frontier if its kernel is compiled.
    compiled = gb.ss.config["jit_c_control"] == "on"
    words_per_entry = 8 if compiled else 0.8
    # A first batch of 64 shows how deep and how wide the walks go, unless one batch does it all.
    size = full if compiled and len(ids) <= full else 64
    P = None
    use_bits = _CAN_COUNT_BITS
    start = 0
    while start < len(ids):
        batch = ids[start : start + size]
        start += size
        if use_bits and P is None:
            P = _with_diagonal(A)
        levels = (
            _bit_levels(P, batch) if use_bits else _frontier_levels(_adjacency(G, reverse), batch)
        )
        depth, pairs = 0, len(batch)
        for depth, counts in levels:
            pairs += int(counts.sum())
            yield depth, counts
        # A level of the bit walk costs a word per edge for each 64 sources, reached or not. The
        # frontier walk costs, over all its levels, the edges of each node that a source reaches.
        use_bits = use_bits and depth * n * len(batch) <= 64 * words_per_entry * pairs
        size = full if use_bits else rows


def total_hops(G):
    """The number of steps between every ordered pair of nodes with a path, added up, as an int."""
    return sum(d * int(counts.sum()) for d, counts in hop_counts(G))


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
        yield depth, counts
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
        yield depth, frontier.reduce_columnwise(agg.count).new().to_dense(fill_value=0)
