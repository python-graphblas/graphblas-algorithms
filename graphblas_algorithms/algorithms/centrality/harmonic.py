from operator import index
from typing import NamedTuple

import numpy as np
from graphblas import Vector, binary, monoid, select, unary
from graphblas.semiring import plus_first

from .._helpers import as_graph, check_real
from ..shortest_paths._distance_batches import distance_batches
from ..shortest_paths._hop_counts import hop_counts
from ..shortest_paths._lengths import equal_weight, reverse

__all__ = ["approximate_harmonic_centrality", "harmonic_centrality"]


class ApproximateHarmonicCentrality(NamedTuple):
    centrality: Vector
    standard_error: Vector


def harmonic_centrality(G, nodes=None, sources=None, *, weighted=True):
    """The sum of `1 / d(v, u)` over the sources `v`, for each node `u` of `nodes`.

    `nodes` and `sources` are each a list of distinct labels or a Vector, by default all nodes. A
    length of 0 adds nothing. The result is a float Vector, in which a node that no source reaches
    has no entry, and one that is not in `nodes` may have one.

    This is for small graphs, or for few `nodes` or `sources`, as it searches from each.
    `approximate_harmonic_centrality` scores every node of a large graph.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.
    """
    G = as_graph(G, weighted=weighted)
    n = len(G)
    nodes, sources = G.list_to_ids(nodes), G.list_to_ids(sources)
    result = Vector(float, n, name="harmonic_centrality")
    # Lengths in floats, as the answer is: integer ones could pass 2**63.
    if nodes is not None and len(nodes) < (n if sources is None else len(sources)):
        # Fewer targets than sources: walk from each target against the edges, as NetworkX does.
        among = None if sources is None else Vector.from_coo(np.unique(sources), True, size=n)
        for ids, D in distance_batches(reverse(G), nodes, dtype=float):
            R = unary.minv[float](select.valuene(D, 0)).new()
            if among is None:
                result[ids] << R.reduce_rowwise(monoid.plus)
            else:
                result[ids] << plus_first(R @ among)
    elif (weight := equal_weight(G)) is not None:
        sums = np.zeros(n)
        for d, where, counts in hop_counts(G, sources):
            sums[where] += counts / (d * float(weight))
        result << select.valuene(Vector.from_dense(sums), 0)
    else:
        for _ids, D in distance_batches(G, sources, dtype=float):
            R = unary.minv[float](select.valuene(D, 0)).new()
            # By column: the sum is over the paths into a node.
            result(monoid.plus) << R.reduce_columnwise(monoid.plus)
    return result


def approximate_harmonic_centrality(G, k=256, *, weighted=True, seed=None):
    """How close each node is to the others, estimated from the paths that start at `k` of them.

    The harmonic centrality of a node is the sum of `1 / d` over the other nodes, where `d` is the
    distance from the other node to it, and a node that cannot reach it adds nothing. The exact
    score needs the paths from every node; this one takes about `k / n` of that time.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
    k : int
        How many nodes to start from, at least 2, chosen at random. With `k` at or above the number
        of nodes the answer is exact.
    weighted : bool
        The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer
        link, pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.
    seed : int or numpy.random.Generator, optional
        The same seed gives the same answer.

    Returns
    -------
    centrality, standard_error : Vector
        Floats, for every node. Four times the `k` halves the error.

    Notes
    -----
    The standard error is right on average over many nodes. It is not a bound for one node, and it
    is too small, even 0, for a node that few of the `k` starting nodes reach. To judge one node
    with `weighted=False`, use `n / (2 * k)` where the standard error is less than that, with `n`
    the number of nodes: the true score is then within twice the error about 19 times in 20.

    Where most nodes are a few steps apart, as in a social network, the nodes come in nearly the
    right order. On a road network much of a score comes from the nodes nearby, and few of them are
    in the sample, so nodes with similar scores come in the wrong order unless `k` is large. The
    errors of one answer are not independent, as they come from the same starting nodes.
    """
    k = index(k)
    if k < 2:
        raise ValueError(f"k must be at least 2; got {k}")
    G = as_graph(G, weighted=weighted)
    check_real(G._A, "The edge weights")
    n = len(G)
    if n < 2:  # no other nodes
        zeros = np.zeros(n)
        return ApproximateHarmonicCentrality(
            Vector.from_dense(zeros, name="centrality"),
            Vector.from_dense(zeros, name="standard_error"),
        )
    k = min(k, n)
    ids = np.sort(np.random.default_rng(seed).choice(n, k, replace=False)).astype(np.uint64)
    known = 0
    sums = np.zeros(n)
    squares = np.zeros(n)
    if (weight := equal_weight(G)) is None:
        weight = 1  # the lengths have the weights in them
        for _ids, D in distance_batches(G, ids, dtype=float):
            R = unary.minv(select.valuene(D, 0)).new()
            sums += R.reduce_columnwise(monoid.plus).new().to_dense(0)
            R << binary.times(R & R)
            squares += R.reduce_columnwise(monoid.plus).new().to_dense(0)
    else:
        # The neighbors add the most, and are known without a sample.
        known = G.get_property("column_degrees-" if G.is_directed() else "degrees-").to_dense(0)
        for d, where, counts in hop_counts(G, ids):
            counts = counts * (d > 1)
            sums[where] += counts / d
            squares[where] += counts / d**2
    # Of a mean over `k` of `n` values: the last factor is for drawing none of them twice.
    variance = np.maximum(squares - sums**2 / k, 0) / (k - 1) / k * (1 - k / n)
    return ApproximateHarmonicCentrality(
        Vector.from_dense((known + sums * (n / k)) / weight, name="centrality"),
        Vector.from_dense(n * np.sqrt(variance) / weight, name="standard_error"),
    )
