"""Sums over the lengths between every pair of nodes, a batch of sources at a time."""

import math

from graphblas import binary, monoid
from graphblas.semiring import plus_times

from ._bfs import _bfs_plain
from ._helpers import _ADVICE, undirected_degrees
from .exceptions import IntegerOverflowError, PointlessConcept
from .shortest_paths._distance_batches import distance_batches

__all__ = ["gutman_index", "hyper_wiener_index", "schultz_index", "wiener_index"]


def wiener_index(G):
    """The sum of the lengths over ordered pairs of nodes, halved on an undirected graph.

    Infinite unless every node reaches every node. Integer lengths are summed exactly, as
    NetworkX sums its Python integers, so the result is an int on a directed graph and a float
    otherwise. Raises IntegerOverflowError rather than let a source's sum of integer lengths
    reach 2**63 in 64 bits.
    """
    if not _connected(G):
        return math.inf
    total = _total(G, lambda ids, D, check: check(D.reduce_rowwise(monoid.plus), 1))
    return total if G.is_directed() else total / 2


def hyper_wiener_index(G):
    """Half the sum of `d + d**2` over the lengths `d` between ordered pairs of nodes.

    Infinite unless the graph is connected; integer lengths are summed exactly.
    """
    if not _connected(G):
        return math.inf

    def rows(ids, D, check):
        terms = binary.plus(D & binary.times(D & D).new()).new()
        return check(terms.reduce_rowwise(monoid.plus), 2)

    return _total(G, rows) / 2


def schultz_index(G):
    """Half the sum of `d(u, v) * (deg(u) + deg(v))` over ordered pairs of nodes.

    A degree counts edges, a self-loop twice, however the lengths are measured, as NetworkX
    counts it. Infinite unless the graph is connected; integer lengths are summed exactly.
    """
    if not _connected(G):
        return math.inf
    degrees = undirected_degrees(G)
    per_node = degrees.to_dense(fill_value=0)

    def rows(ids, D, check):
        # `deg(u)` times the sum of `d(u, v)`, plus the sum of `d(u, v) * deg(v)`.
        lengths = check(D.reduce_rowwise(monoid.plus), 1)
        weighted = check(plus_times(D @ degrees), 1, scale=int(per_node.max(initial=0)))
        return [a * b + c for a, b, c in zip(_items(per_node[ids]), lengths, weighted, strict=True)]

    return _total(G, rows) / 2


def gutman_index(G):
    """Half the sum of `d(u, v) * deg(u) * deg(v)` over ordered pairs of nodes.

    Degrees as for `schultz_index`. Infinite unless the graph is connected; integer lengths are
    summed exactly.
    """
    if not _connected(G):
        return math.inf
    degrees = undirected_degrees(G)
    per_node = degrees.to_dense(fill_value=0)

    def rows(ids, D, check):
        weighted = check(plus_times(D @ degrees), 1, scale=int(per_node.max(initial=0)))
        return [a * b for a, b in zip(_items(per_node[ids]), weighted, strict=True)]

    return _total(G, rows) / 2


def _connected(G):
    """Every node reaches every node: one reaches all and all reach it. The null graph raises."""
    n = len(G)
    if n == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    source = next(iter(G))
    directions = (False, True) if G.is_directed() else (False,)
    return all(_bfs_plain(G, source, transpose=t).nvals == n for t in directions)


def _total(G, rows):
    """The sum, over the batches of every source, of the per-source values `rows` lists.

    `rows(ids, D, check)` gets a batch and `check`, which turns a Vector of per-source sums of
    terms in `D` into Python numbers, raising IntegerOverflowError first where an integer sum
    could have wrapped. Integers are added as Python ints, so the total is exact.
    """
    n = len(G)
    total = 0
    for ids, D in distance_batches(G):
        if D.dtype.np_type.kind in "iu":
            longest = max(D.reduce_scalar(monoid.max).get(0), -D.reduce_scalar(monoid.min).get(0))
        else:
            longest = None

        def check(sums, power, *, scale=1, longest=longest):
            # A per-source sum adds up to `n` terms of at most `scale * longest**power`.
            if longest is not None and n * scale * longest**power >= 2**63:
                raise IntegerOverflowError(
                    f"integer lengths up to {longest} between {n} nodes could make a sum of "
                    f"them reach 2**63, {_ADVICE}"
                )
            return _items(sums.new().to_dense(fill_value=0))

        total += sum(rows(ids, D, check))
    return total


def _items(array):
    """Python numbers: ints stay exact when multiplied and added."""
    return array.tolist()
