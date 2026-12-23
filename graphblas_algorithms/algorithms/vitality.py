"""Closeness vitality: how much of the total distance between nodes goes when a node does."""

import math

import numpy as np
from graphblas import Matrix, Vector
from graphblas.semiring import bor_band

from ._helpers import as_graph
from .exceptions import PointlessConcept
from .shortest_paths._hop_counts import _ALL_BITS, _CAN_COUNT_BITS, _with_diagonal
from .shortest_paths._lengths import equal_weight
from .wiener import wiener_index as _wiener_index

__all__ = ["closeness_vitality"]

_BLOCK_WORDS = 128  # per node; measured, 32 and 512 are slower


def closeness_vitality(G, nodes=None, *, weighted=True, wiener_index=None):
    """The Wiener index of the graph, less that of the graph without the node, for each node.

    `nodes` is a list of distinct labels or a Vector, by default all nodes; the result is a Vector
    with an entry for each. `wiener_index` is that of `G`, found if None. Removing a node that
    others need to reach each other gives `-inf`. If `G` itself is not connected the result is `inf`
    where removing the node connects it, and NaN elsewhere.

    A Matrix is read as directed. For a symmetric one pass `Graph(A)`, or the result differs.

    Unequal weights are slow, tens of times slower than equal ones: they take a Wiener index for
    each node that can go without disconnecting the rest.

    This is for small graphs, even with few `nodes`, as it searches from every node.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.
    """
    G = as_graph(G, weighted=weighted)
    n = len(G)
    ids = np.arange(n) if nodes is None else np.asarray(G.list_to_ids(nodes), np.int64)
    if wiener_index is None:
        wiener_index = _wiener_index(G, weighted=True)
    if len(ids) == 0:
        return Vector(float, n, name="closeness_vitality")
    if n == 1:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    P = _with_diagonal(G.get_property("offdiag"))
    connected = _all_reached_without(P, ids)
    if G.is_directed():
        connected &= _all_reached_without(_with_diagonal(G.get_property("AT")), ids)
    without = np.full(len(ids), math.inf)
    # On more nodes than fit in a block, bits would save a third of the time, but their memory
    # grows with the square of the number of nodes.
    use_bits = _CAN_COUNT_BITS and n <= 64 * _BLOCK_WORDS
    if use_bits and (weight := equal_weight(G)) is not None:
        # As a float, since the product can pass 2**63.
        without[connected] = _hops_without(P, ids[connected]) * float(weight)
        if not G.is_directed():
            without /= 2
    else:
        without[connected] = [
            _wiener_index(_without(G, i), weighted=True) for i in ids[connected].tolist()
        ]
    with np.errstate(invalid="ignore"):  # inf - inf
        values = wiener_index - without
    return Vector.from_coo(ids, values, float, size=n, name="closeness_vitality")


def _without(G, i):
    keep = np.delete(np.arange(len(G)), i)
    return G._of(G._A[keep, keep].new(), G._weight)


def _hops_without(P, ids):
    """The hops over all ordered pairs of the other nodes, added up, without each node of `ids`.

    None of them is needed to connect the others.
    """
    n = P.nrows
    result = np.empty(len(ids), np.int64)
    # A block of words for each removed node holds a bit for each source, as in `hop_counts`.
    words = -(-n // 64)
    every = np.arange(n)
    sources = np.zeros((n, words), np.uint64)
    sources[every, every // 64] = _bit(every)
    size = max(1, _BLOCK_WORDS // words)
    for start in range(0, len(ids), size):
        batch = ids[start : start + size]
        b = len(batch)
        keep = np.full((n, b, words), _ALL_BITS)
        keep[batch, np.arange(b)] = 0
        keep = keep.reshape(n, -1)
        # A pair `d` hops apart is not yet reached after each of 0 to `d - 1` steps.
        hops = np.full(b, (n - 1) * (n - 2))
        for bits in _spread(P, np.tile(sources, b) & keep, keep):
            reached = np.bitwise_count(bits).reshape(n, b, words).sum(axis=(0, 2), dtype=np.int64)
            hops += (n - 1) ** 2 - reached
        result[start : start + size] = hops
    return result


def _all_reached_without(P, ids):
    """For each node of `ids`, whether one node reaches all the others when it is removed."""
    n = P.nrows
    j = np.arange(len(ids))
    keep = np.full((n, -(-len(ids) // 64)), _ALL_BITS)
    keep[ids, j // 64] = ~_bit(j)
    source = np.zeros_like(keep)
    np.bitwise_or.at(source, (np.where(ids == 0, 1, 0), j // 64), _bit(j))
    bits = source
    for bits in _spread(P, source, keep):  # noqa: B007
        pass
    reached = np.bitwise_and.reduce(bits | ~keep, axis=0)
    return reached[j // 64] & _bit(j) != 0


def _bit(i):
    return np.uint64(1) << (i % 64).astype(np.uint64)


def _spread(P, bits, keep):
    """Yield the bits at each node, step by step, until a step adds none.

    A step gives a node the bits of its neighbors, except those not in `keep` at that node.
    """
    step = bor_band["UINT64"]
    while True:
        after = step(P @ Matrix.from_dense(bits)).new().to_dense() & keep
        if np.array_equal(after, bits):
            return
        yield after
        bits = after
