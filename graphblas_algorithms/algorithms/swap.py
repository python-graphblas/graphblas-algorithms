import numpy as np
from graphblas import Matrix

from graphblas_algorithms import Graph

from ._bfs import walk
from ._helpers import as_undirected_graph, rowwise
from .components import _labels

__all__ = ["rewire"]


def rewire(G, rounds=100, *, connected=False, seed=None):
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
    connected : bool
        Keep each component of `G` in one piece, and apart from the others. Every such graph is
        equally likely. This is for measures of paths, such as `average_shortest_path_length`. A
        round takes a few times as long, as it takes a search of the graph. If the graph has nearly
        all possible edges, few of them can swap, and more rounds are needed.
    seed : int or numpy.random.Generator, optional
        As for `numpy.random.default_rng`.

    Returns
    -------
    Graph
        With the labels of `G`, without weights and without self-loops.
    """
    G = as_undirected_graph(G)
    if rounds < 0:
        raise ValueError(f"rounds must not be negative; got {rounds}")
    n = len(G)
    rows, cols, _ = rowwise(G.get_property("U-")).to_coo(values=False)
    # To swap in a graph is to swap in its complement, and the fewer edges, the fewer swaps fail
    dense = not connected and rows.size > n * (n - 1) // 4
    if dense:
        rows, cols = _complement(rows, cols, n)
    label = _labels.weak_labels(G) if connected else None
    rows, cols = _swap_edges(rows, cols, rounds, np.random.default_rng(seed), label)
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


def _swap_edges(rows, cols, rounds, rng, label=None):
    """Swap the ends of random pairs of edges; each edge is given once, with `row < col`.

    With `label`, the component of each node, only swaps that `_pair_by_level` finds.

    A pair swaps only if none of its two edges and the two that would replace them is also an edge
    of another pair, or would be. That treats old and new edges alike, so a round is as likely to
    lead from one graph to another as back, which is what makes all graphs equally likely.
    """
    half, low = np.uint64(32), np.uint64(2**32 - 1)
    edges = rows << half | cols
    k = edges.size // 2
    owner_bits = np.uint64(2 ** k.bit_length() - 1)
    for _ in range(rounds):
        rng.shuffle(edges)
        if label is not None:
            edges, k, level = _pair_by_level(edges, label, rng)
        first, second = edges[:k], edges[k : 2 * k]
        u, v = first >> half, first & low
        x, y = second >> half, second & low
        coins = rng.integers(16, size=k, dtype=np.uint8)
        turned = coins % 2 == 1
        if label is not None:
            # `u` and `x` are to be joined. If both edges lead down a level, one of the two has to
            # be an upper end and the other a lower end.
            up = level[u] - level[v], level[x] - level[y]
            turned = np.where((up[0] == 0) | (up[1] == 0), turned, up[0] == up[1])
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
        pairs = np.arange(k, dtype=np.uint64)
        # The edges that are in no pair have the number k
        owners = np.concatenate(
            [pairs, pairs, pairs, pairs, np.full(edges.size - 2 * k, k, np.uint64)]
        )
        words = words & ~owner_bits | owners
        words.sort()
        equal = (words[1:] ^ words[:-1]) <= owner_bits
        swap[words[1:][equal] & owner_bits] = False
        swap[words[:-1][equal] & owner_bits] = False
        np.copyto(first, new_first, where=swap[:k])
        np.copyto(second, new_second, where=swap[:k])
    return edges >> half, edges & low


def _pair_by_level(edges, label, rng):
    """Pair edges that can swap without cutting a component in two.

    Take the levels of a breadth-first search from a random node of each component, or from both
    ends of a random edge. An edge leads to the next level, or to a node on the same level. Two
    edges are paired if their upper ends are on the same level. When they swap, each lower end gets
    another neighbor on the level above, so all levels stay as they are. An edge between two roots
    never swaps, so all nodes are still reached.

    A round is as likely as the way back: the new graph has the same levels from the same roots, and
    the same pairs with new edges for old. Every connected graph with the same degrees can come out.
    Single swaps link them all (Taylor, "Constrained switchings in graphs", 1981, theorem 3.3). Each
    such swap, or two by way of the third graph on the same four ends, can happen from the middle of
    a shortest path between two of the ends.

    Returns the edges in another order, first and second edges of the pairs before the others, the
    number of pairs, and the level of each node.
    """
    half, low = np.uint64(32), np.uint64(2**32 - 1)
    n = label.size
    rows, cols = edges >> half, edges & low
    if rng.integers(2):
        nodes = rng.permutation(n)
        roots = nodes[np.unique(label[nodes], return_index=True)[1]]
    else:
        chosen = np.unique(label[rows], return_index=True)[1]
        roots = np.concatenate([rows[chosen], cols[chosen]])
    A = Matrix.from_coo(np.append(rows, cols), np.append(cols, rows), True, nrows=n, ncols=n)
    level = walk(Graph._of(A, None, None), roots.astype(np.uint64))[0].to_dense(0, dtype=np.int64)
    # The edges of a component with an upper end on one level have a number of their own
    kind = label[rows] * (level.max(initial=0) + 1) + np.minimum(level[rows], level[cols])
    # The edge between two roots shares an end with all others of its number. In a pair, it would
    # keep the other edge from a swap
    kind = np.where(level[rows] + level[cols] > 0, kind, -1 - label[rows])
    order = np.argsort(kind, kind="stable")  # else a seed gives another graph on another processor
    kind = kind[order]
    new = np.append(True, kind[1:] != kind[:-1])[: kind.size]
    place = np.arange(kind.size) - np.flatnonzero(new)[np.cumsum(new) - 1]
    first = np.flatnonzero(place[1:] % 2 == 1)
    single = np.ones(kind.size, bool)
    single[first] = single[first + 1] = False
    order = order[np.concatenate([first, first + 1, np.flatnonzero(single)])]
    return edges[order], first.size, level
