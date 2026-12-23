import numpy as np
from graphblas import Vector, binary, replace, unary
from graphblas.semiring import any_pair, min_second

from ._helpers import as_undirected_graph, axb_options, offdiag_as_stored
from .exceptions import NotIndependent

__all__ = ["greedy_color", "maximal_independent_set"]


def maximal_independent_set(G, nodes=(), *, seed=None):
    """A set of nodes, no two of them neighbors, that no other node can join.

    It is large, as nodes with few neighbors are taken first more often than not, but there may
    be larger ones.

    Parameters
    ----------
    G : Graph
        Weights are ignored, and so are self-loops, except at `nodes`.
    nodes : list of labels or Vector, optional
        Nodes that the set must have. NotIndependent is raised if two of them are neighbors, or
        one has a self-loop.
    seed : int or numpy.random.Generator, optional
        The same seed gives the same set.

    Returns
    -------
    Vector
        True at the nodes of the set, with no entry elsewhere.
    """
    G = as_undirected_graph(G)
    draws = np.random.default_rng(seed).random(len(G))
    turn = _turns(draws * (1 + G.get_property("degrees-").to_dense(0)))
    A = offdiag_as_stored(G)
    given = G.list_to_vector(nodes)
    beside = any_pair[bool](G._A @ given).new()
    if (given & beside).new().nvals:
        raise NotIndependent("some of the nodes are neighbors")
    turn = turn.dup(mask=~(given | beside).new().S)
    chosen = _first_independent_set(A, turn, "maximal_independent_set")
    chosen(given.S) << True
    return chosen


def greedy_color(G, *, largest_first=True, seed=None):
    """A number for each node, different from those of its neighbors, using few numbers.

    The nodes take turns, and each takes the smallest number that no neighbor has taken. The nodes
    of a color can be worked on at the same time where neighbors would get in each other's way.

    Parameters
    ----------
    G : Graph
        Weights are not read, and a self-loop only adds to its node's degree.
    largest_first : bool
        Whether the nodes go by degree, the largest first and equals in node order, which mostly
        takes fewer colors. Otherwise they go in random order.
    seed : int or numpy.random.Generator, optional
        For the random order. The same seed gives the same colors.

    Returns
    -------
    Vector
        An integer for every node, from 0. At most one more than the largest degree are used.
    """
    G = as_undirected_graph(G)
    if largest_first:
        with_loop, without = (G.get_property(f"degrees{sign}").to_dense(0) for sign in "+-")
        order = np.argsort(without - 2 * with_loop, kind="stable")  # a loop has two ends
    else:
        order = np.random.default_rng(seed).permutation(len(G))
    # One node at a time. Rounds that color every node whose earlier neighbors are done were no
    # faster on most graphs, and a thousand times slower on a long path.
    indptr, indices, _ = G._A.to_csr()
    color = [-1] * len(G)
    rows = zip(order.tolist(), indptr[order].tolist(), indptr[order + 1].tolist(), strict=True)
    for node, start, stop in rows:
        taken = {color[neighbor] for neighbor in indices[start:stop].tolist()}
        number = 0
        while number in taken:
            number += 1
        color[node] = number
    return Vector.from_dense(np.array(color, np.int64), name="greedy_color")


def _turns(order):
    """Each node's place when the nodes are sorted by `order`."""
    turn = np.empty(len(order), np.int64)
    turn[np.argsort(order)] = np.arange(len(order))
    return Vector.from_dense(turn, name="turn")


def _degree_steps(degrees):
    """Degrees rounded down to steps of about a fifth, as small integers that sort like them.

    For taking nodes or edges by degree, in random order within a step. By exact degree, each may
    have to wait for the one before it, and there would be as many rounds as degrees.
    """
    return (4 * np.log2(degrees)).astype(np.uint8)


def _first_independent_set(A, turn, name=None):
    """The set that the nodes of `turn` make by joining, in turn, unless a neighbor has joined.

    The neighbors of a node are in its row of `A`, which need not be symmetric.

    A node can join as soon as every neighbor whose turn is earlier has been turned away, so in
    each round many do (Blelloch, Fineman and Shun, 2012).
    """
    chosen = Vector(bool, turn.size, name=name)
    waiting = turn.dup()
    while waiting.nvals:
        earliest = min_second[int](A @ waiting).new(mask=waiting.S, **axb_options(waiting.S, "dot"))
        behind = binary.lt(earliest & waiting).new()
        joining = unary.one[bool](waiting).new(mask=~behind.V)
        chosen(joining.S) << True
        joining(binary.lor) << any_pair[bool](A @ joining)
        waiting(~joining.S, replace) << waiting
    return chosen
