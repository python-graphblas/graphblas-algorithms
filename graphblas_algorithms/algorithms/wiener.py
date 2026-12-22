"""Sums over the lengths between every pair of nodes, a batch of sources at a time."""

import math

from graphblas import binary, monoid
from graphblas.semiring import plus_times

from ._bfs import walk
from ._helpers import _ADVICE, undirected_degrees
from .exceptions import PointlessConcept
from .shortest_paths._distance_batches import distance_batches
from .shortest_paths._hop_counts import equal_weight, hop_counts, total_hops
from .shortest_paths.weighted import without_nan

__all__ = ["gutman_index", "hyper_wiener_index", "schultz_index", "wiener_index"]


def wiener_index(G):
    """The sum of the lengths over ordered pairs of nodes, halved on an undirected graph.

    Infinite unless every node reaches every node. A directed graph's integer lengths have an
    integer sum, and OverflowError is raised rather than let it wrap at 2**63.
    """
    if not _connected(G):
        return math.inf
    if (weight := equal_weight(G)) is not None:
        total = total_hops(G) * weight
        return total if G.is_directed() else total / 2
    if not G.is_directed():
        return _total(G, lambda ids, D: _sum(D)) / 2
    total = 0
    for _ids, D in distance_batches(G):
        is_integer = D.dtype.np_type.kind in "iu"
        if is_integer and abs(D.reduce_scalar(monoid.plus["FP64"]).get(0)) >= 2**62:
            raise OverflowError(f"integer lengths could sum to 2**63, {_ADVICE}")
        total += _sum(D)
    return total


def hyper_wiener_index(G):
    """Half the sum of `d + d**2` over the lengths `d` between ordered pairs of nodes.

    Infinite unless the graph is connected.
    """
    if not _connected(G):
        return math.inf
    if (weight := equal_weight(G)) is not None:
        lengths = ((d * float(weight), int(counts.sum())) for d, _, counts in hop_counts(G))
        return sum(count * (d + d * d) for d, count in lengths) / 2
    return _total(G, lambda ids, D: _sum(D) + _sum(binary.times(D & D).new())) / 2


def schultz_index(G):
    """Half the sum of `d(u, v) * (deg(u) + deg(v))` over ordered pairs of nodes.

    A degree counts edges, a self-loop twice, however the lengths are measured, as NetworkX
    counts it. Infinite unless the graph is connected.
    """
    if not _connected(G):
        return math.inf
    # The lengths are symmetric, so each of the two terms sums to the same.
    degrees = undirected_degrees(G)
    return _total(G, lambda ids, D: plus_times(D @ degrees).new().reduce(monoid.plus).get(0.0))


def gutman_index(G):
    """Half the sum of `d(u, v) * deg(u) * deg(v)` over ordered pairs of nodes.

    Degrees as for `schultz_index`. Infinite unless the graph is connected.
    """
    if not _connected(G):
        return math.inf
    degrees = undirected_degrees(G)

    def term(ids, D):
        return plus_times(degrees[ids].new() @ plus_times(D @ degrees).new()).get(0.0)

    return _total(G, term) / 2


def _connected(G):
    """Every node reaches every node: one reaches all and all reach it. The null graph raises."""
    G = without_nan(G)  # no path takes an edge of NaN
    n = len(G)
    if n == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    directions = ("out", "in") if G.is_directed() else ("out",)
    return all(walk(G, [0], direction=direction)[0].nvals == n for direction in directions)


def _total(G, term):
    """The sum of `term(ids, D)` over the batches of sources `ids`, the lengths `D` in floats."""
    return sum(term(ids, D) for ids, D in distance_batches(G, dtype=float))


def _sum(D):
    return D.reduce_scalar(monoid.plus).get(0)
