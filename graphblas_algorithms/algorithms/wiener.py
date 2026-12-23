"""Sums over the lengths between every pair of nodes, a batch of sources at a time."""

import math

from graphblas import binary, monoid
from graphblas.semiring import plus_times

from ._helpers import _ADVICE, as_graph, as_undirected_graph, undirected_degrees
from .shortest_paths._distance_batches import distance_batches
from .shortest_paths._hop_counts import hop_counts, total_hops
from .shortest_paths._lengths import equal_weight, every_pair_has_a_length, without_nan

__all__ = ["gutman_index", "hyper_wiener_index", "schultz_index", "wiener_index"]


def wiener_index(G, *, weighted=True):
    """The sum of the lengths over ordered pairs of nodes, halved on an undirected graph.

    Infinite unless every node reaches every node. A directed graph's integer lengths have an
    integer sum, and OverflowError is raised rather than let it wrap at 2**63. A Matrix is read as a
    directed graph. For a symmetric one pass `Graph(A)`, or the sum doubles.

    A Matrix is read as directed. For a symmetric one pass `Graph(A)`, or the result differs.

    This is for small graphs, as it searches from every node.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.
    """
    G = as_graph(G, weighted=weighted)
    if not every_pair_has_a_length(G):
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


def hyper_wiener_index(G, *, weighted=True):
    """Half the sum of `d + d**2` over the lengths `d` between ordered pairs of nodes.

    Infinite unless the graph is connected.

    This is for small graphs, as it searches from every node.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.
    """
    G = as_undirected_graph(G, weighted=weighted)
    if not every_pair_has_a_length(G):
        return math.inf
    if (weight := equal_weight(G)) is not None:
        lengths = ((d * float(weight), counts) for d, _, counts in hop_counts(G))
        return float(sum((counts * (d + d * d)).sum() for d, counts in lengths)) / 2
    return _total(G, lambda ids, D: _sum(D) + _sum(binary.times(D & D).new())) / 2


def schultz_index(G, *, weighted=True):
    """Half the sum of `d(u, v) * (deg(u) + deg(v))` over ordered pairs of nodes.

    A degree counts edges, a self-loop twice, however the lengths are measured, as NetworkX
    counts it. Infinite unless the graph is connected.

    This is for small graphs, as it searches from every node.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.
    """
    G = as_undirected_graph(G, weighted=weighted)
    if not every_pair_has_a_length(G):
        return math.inf
    # The lengths are symmetric, so each of the two terms sums to the same.
    degrees = undirected_degrees(without_nan(G))
    return _total(G, lambda ids, D: plus_times(D @ degrees).new().reduce(monoid.plus).get(0.0))


def gutman_index(G, *, weighted=True):
    """Half the sum of `d(u, v) * deg(u) * deg(v)` over ordered pairs of nodes.

    Degrees as for `schultz_index`. Infinite unless the graph is connected.

    This is for small graphs, as it searches from every node.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.
    """
    G = as_undirected_graph(G, weighted=weighted)
    if not every_pair_has_a_length(G):
        return math.inf
    degrees = undirected_degrees(without_nan(G))

    def term(ids, D):
        return plus_times(degrees[ids].new() @ plus_times(D @ degrees).new()).get(0.0)

    return _total(G, term) / 2


def _total(G, term):
    """The sum of `term(ids, D)` over the batches of sources `ids`, the lengths `D` in floats."""
    return sum(term(ids, D) for ids, D in distance_batches(G, dtype=float))


def _sum(D):
    return D.reduce_scalar(monoid.plus).get(0)
