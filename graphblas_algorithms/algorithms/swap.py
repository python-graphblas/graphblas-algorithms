import numpy as np
from graphblas import Matrix

from graphblas_algorithms import Graph

from ._helpers import as_undirected_graph

__all__ = ["rewire"]


def rewire(G, rounds=100, *, seed=None):
    """A random graph in which every node has as many neighbors as in `G`.

    It shows what the degrees alone explain: if `G` has more triangles than such graphs do, there is
    more to it than its degrees. Take the mean of several, each with another `seed`.

    In each round every edge is paired with another, and most pairs swap ends: `u-v` and `x-y`
    become `u-x` and `v-y`, unless that makes a self-loop or an edge that is there already. Given
    enough rounds, every graph with these degrees is equally likely. The default was enough for the
    graphs measured, and 10 for sparse ones without large hubs. Only where the degrees leave little
    choice, as with a core that is tied to nearly every node, did it take 1000.
    `nx.double_edge_swap` makes such a graph one swap at a time.

    Parameters
    ----------
    G : Graph
        Undirected. Self-loops are ignored.
    rounds : int
    seed : int or numpy.random.Generator, optional
        As for `numpy.random.default_rng`.

    Returns
    -------
    Graph
        With the labels of `G`, without weights and without self-loops.
    """
    G = as_undirected_graph(G, values=False)
    if rounds < 0:
        raise ValueError(f"rounds must not be negative; got {rounds}")
    n = len(G)
    rows, cols, _ = G.get_property("U-").to_coo(values=False)
    # To swap in a graph is to swap in its complement, and the fewer edges, the fewer swaps fail
    dense = rows.size > n * (n - 1) // 4
    if dense:
        rows, cols = _complement(rows, cols, n)
    rows, cols = _swap_edges(rows, cols, rounds, np.random.default_rng(seed))
    if dense:
        rows, cols = _complement(rows, cols, n)
    rows, cols = np.concatenate([rows, cols]), np.concatenate([cols, rows])
    A = Matrix.from_coo(rows, cols, True, nrows=n, ncols=n)
    return Graph._of(A, None, G._key_to_id)


def _complement(rows, cols, n):
    """The pairs `row < col` of nodes that are not among those given, which all have `row < col`."""
    absent = np.triu(np.ones((n, n), bool), 1)
    absent[rows, cols] = False
    return tuple(ends.astype(np.uint64) for ends in np.nonzero(absent))


def _swap_edges(rows, cols, rounds, rng):
    """Swap the ends of random pairs of edges; each edge is given once, with `row < col`.

    A pair swaps only if none of its two edges and the two that would replace them is also an edge
    of another pair, or would be. That treats old and new edges alike, so a round is as likely to
    lead from one graph to another as back, which is what makes all graphs equally likely.
    """
    half, low = np.uint64(32), np.uint64(2**32 - 1)
    edges = rows << half | cols
    k = edges.size // 2
    pairs = np.arange(k, dtype=np.uint64)
    # An odd edge out is a pair of its own, number k
    owners = np.concatenate([pairs, pairs, pairs, pairs, np.full(edges.size % 2, k, np.uint64)])
    owner_bits = np.uint64(2 ** k.bit_length() - 1)
    for _ in range(rounds):
        rng.shuffle(edges)
        first, second = edges[:k], edges[k : 2 * k]
        u, v = first >> half, first & low
        x, y = second >> half, second & low
        coins = rng.integers(16, size=k, dtype=np.uint8)
        turned = coins % 2 == 1
        x, y = np.where(turned, y, x), np.where(turned, x, y)
        new_first = np.minimum(u, x) << half | np.maximum(u, x)
        new_second = np.minimum(v, y) << half | np.maximum(v, y)
        # Some pairs sit out, so that any one swap can happen alone and every graph be reached. Such
        # a pair proposes the edges it has. They are then there twice, which rules out its swap
        # below, and it keeps no other pair from a new edge.
        np.copyto(new_first, first, where=coins < 2)
        np.copyto(new_second, second, where=coins < 2)
        swap = np.ones(k + 1, bool)
        swap[:k] = (u != x) & (v != y)
        # To find equal edges with one sort, which also says whose they are, the low bits of each
        # hash give way to the pair's number. Two edges may hash alike; the next round has another
        # multiplier.
        words = np.concatenate([first, second, new_first, new_second, edges[2 * k :]])
        words *= rng.integers(2**63, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
        words = words & ~owner_bits | owners
        words.sort()
        equal = (words[1:] ^ words[:-1]) <= owner_bits
        swap[words[1:][equal] & owner_bits] = False
        swap[words[:-1][equal] & owner_bits] = False
        np.copyto(first, new_first, where=swap[:k])
        np.copyto(second, new_second, where=swap[:k])
    return edges >> half, edges & low
