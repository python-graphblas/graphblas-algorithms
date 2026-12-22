import numpy as np
from graphblas import Matrix, Vector, agg, binary, replace, unary
from graphblas.semiring import any_pair, min_second, plus_pair

from ._helpers import as_undirected_graph

__all__ = ["greedy_color", "maximal_independent_set"]


def maximal_independent_set(G, *, seed=None):
    """A set of nodes, no two of them neighbors, that no other node can join.

    It is large, as nodes with few neighbors are taken first more often than not, but there may
    be larger ones.

    Parameters
    ----------
    G : Graph
        Weights and self-loops are ignored.
    seed : int or numpy.random.Generator, optional
        The same seed gives the same set.

    Returns
    -------
    Vector
        True at the nodes of the set, with no entry elsewhere.
    """
    G = as_undirected_graph(G, values=False)
    draws = np.random.default_rng(seed).random(len(G))
    turn = _turns(draws * (1 + G.get_property("degrees-").to_dense(0)))
    return _first_independent_set(G.get_property("offdiag"), turn, "maximal_independent_set")


def greedy_color(G, *, seed=None):
    """A number for each node, different from those of its neighbors, using few numbers.

    The nodes take turns, those with the most neighbors first, and each takes the smallest number
    that no neighbor has taken. The nodes of a color can be worked on at the same time where
    neighbors would get in each other's way.

    Parameters
    ----------
    G : Graph
        Weights and self-loops are ignored.
    seed : int or numpy.random.Generator, optional
        Orders the nodes with equally many neighbors. The same seed gives the same colors.

    Returns
    -------
    Vector
        An integer for every node, from 0. At most one more than the largest degree are used.
    """
    G = as_undirected_graph(G, values=False)
    n = len(G)
    draws = np.random.default_rng(seed).random(n)
    turn = _turns(draws - G.get_property("degrees-").to_dense(0)).to_dense()
    # Each edge from the node whose turn is earlier to the later one, so no node is in a cycle.
    rows, cols, _ = G.get_property("offdiag").to_coo(values=False, sort=False)
    onward = turn[rows] < turn[cols]
    later = Matrix.from_coo(rows[onward], cols[onward], True, nrows=n, ncols=n)
    earlier = later.T.new()
    color = np.empty(n, np.int64)
    waiting_for = earlier.reduce_rowwise(agg.count).new(int)
    ready = np.flatnonzero(waiting_for.to_dense(0) == 0)
    while ready.size:
        # A node takes its color once all its earlier neighbors have, and lets the later ones know.
        node, neighbor, _ = earlier[ready, :].new().to_coo(values=False)
        color[ready] = _smallest_missing(node, color[neighbor], ready.size)
        done = Vector.from_coo(ready, True, size=n)
        fewer = plus_pair[int](done @ later).new()
        waiting_for(binary.minus) << fewer
        ready = waiting_for.dup(mask=fewer.S).select("==", 0).new().to_coo(values=False)[0]
    return Vector.from_dense(color, name="greedy_color")


def _smallest_missing(group, number, n_groups):
    """The smallest number from 0 that is not among the numbers of each group."""
    top = int(number.max(initial=0)) + 1
    group, number = np.divmod(np.unique(group.astype(np.int64) * top + number), top)
    counts = np.bincount(group, minlength=n_groups)
    # A group's numbers now ascend, so up to the first gap each equals its place.
    place = np.arange(len(number)) - np.repeat(np.cumsum(counts) - counts, counts)
    gap = number != place
    np.minimum.at(counts, group[gap], place[gap])
    return counts


def _turns(order):
    """Each node's place when the nodes are sorted by `order`."""
    turn = np.empty(len(order), np.int64)
    turn[np.argsort(order)] = np.arange(len(order))
    return Vector.from_dense(turn, name="turn")


def _first_independent_set(A, turn, name=None):
    """The set that the nodes of `turn` make by joining, in turn, unless a neighbor has joined.

    A node can join as soon as every neighbor whose turn is earlier has been turned away, so in
    each round many do (Blelloch, Fineman and Shun, 2012).
    """
    chosen = Vector(bool, turn.size, name=name)
    waiting = turn.dup()
    while waiting.nvals:
        earliest = min_second[int](A @ waiting).new(mask=waiting.S)
        behind = binary.lt(earliest & waiting).new()
        joining = unary.one[bool](waiting).new(mask=~behind.V)
        chosen(joining.S) << True
        joining(binary.lor) << any_pair[bool](A @ joining)
        waiting(~joining.S, replace) << waiting
    return chosen
