"""Nodes that take turns, as many at a time as do not get in each other's way."""

import numpy as np
from graphblas import Vector, binary, replace, unary
from graphblas.semiring import any_pair, min_second

from ._helpers import axb_options


def turns(order):
    """Each node's place when the nodes are sorted by `order`."""
    turn = np.empty(len(order), np.int64)
    turn[np.argsort(order)] = np.arange(len(order))
    return Vector.from_dense(turn, name="turn")


def degree_steps(degrees):
    """Degrees rounded down to steps of about a fifth, as small integers that sort like them.

    For taking nodes or edges by degree, in random order within a step. By exact degree, each may
    have to wait for the one before it, and there would be as many rounds as degrees.
    """
    return (4 * np.log2(degrees)).astype(np.uint8)


def first_independent_set(A, turn, name=None):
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
