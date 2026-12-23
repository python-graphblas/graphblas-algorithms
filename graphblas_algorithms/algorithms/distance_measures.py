import math

import numpy as np
from graphblas import Vector, monoid, select

from ._helpers import as_graph, not_connected
from .centrality.harmonic import harmonic_centrality
from .exceptions import PointlessConcept
from .shortest_paths._distance_batches import _batch_size, distance_batches, reverse
from .shortest_paths.distances_alg import distance_from

__all__ = [
    "approximate_diameter",
    "center",
    "diameter",
    "eccentricity",
    "harmonic_diameter",
    "periphery",
    "radius",
]


def eccentricity(G, nodes=None, *, weighted=True):
    """The greatest length from each node of `nodes` to any node, by row number.

    `nodes` is a list of distinct labels or a Vector, by default all nodes. `G.vector_to_dict` gives
    the result by label. Raises NoPath when one of the nodes does not reach every node, and
    Unbounded on a negative cycle.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G, weighted=weighted)
    n = len(G)
    if n == 0:
        raise PointlessConcept("Cannot compute eccentricity of a null graph.")
    result = None
    for ids, D in distance_batches(G, nodes):
        # A row holds `n` entries when its source reaches every node.
        if D.nvals != D.nrows * n:
            raise not_connected(G)
        if result is None:
            result = Vector(D.dtype, n, name="eccentricity")
        result[ids] << D.reduce_rowwise(monoid.max)
    return Vector(int, n, name="eccentricity") if result is None else result


def _bounded_eccentricity(G, *, greatest, ties):
    """The eccentricities of enough nodes of an undirected `G` to hold every extreme one.

    A walk from `s` bounds the eccentricity of each node `i` at length `d` from it:
    `max(d, ecc(s) - d) <= ecc(i) <= ecc(s) + d` (Takes and Kosters). Nodes are walked from, in
    batches that double, until no other node's bounds allow an eccentricity beyond the greatest
    (or least) one found, or with `ties`, equal to it. The lengths must be integers: rounding
    could make a bound wrong.
    """
    n = len(G)
    if n == 0:
        raise PointlessConcept("Cannot compute eccentricity of a null graph.")
    lower = np.zeros(n, np.int64)
    upper = np.full(n, np.iinfo(np.int64).max)
    ecc = np.zeros(n, np.int64)
    known = np.zeros(n, bool)
    degrees = G.get_property("degrees+").to_dense(fill_value=0)
    size = 1
    while True:
        open_ = ~known
        if known.any() and greatest:
            extreme = ecc[known].max()
            open_ &= upper >= extreme if ties else upper > extreme
        elif known.any():
            extreme = ecc[known].min()
            open_ &= lower <= extreme if ties else lower < extreme
        if not open_.any():
            break
        # Half from the least lower bounds (central nodes, which bring the upper bounds down),
        # the rest from the greatest upper bounds (outlying ones, which bring the lower bounds
        # up); the higher degree first among equals.
        candidates = np.flatnonzero(open_)
        by_lower = candidates[np.lexsort((-degrees[candidates], lower[candidates]))]
        by_upper = candidates[np.lexsort((-degrees[candidates], -upper[candidates]))]
        picks = np.concatenate([by_lower[: (size + 1) // 2], by_upper[:size]])
        _, first = np.unique(picks, return_index=True)
        for ids, D in distance_batches(G, G.list_to_keys(picks[np.sort(first)][:size])):
            if D.nvals != D.nrows * n:
                raise not_connected(G)
            dtype = D.dtype
            d = D.to_dense().astype(np.int64, copy=False)
            e = d.max(axis=1)
            ecc[ids] = e
            known[ids] = True
            # One scratch array for both bounds, and the batch let go before the next is walked.
            t = np.subtract(e[:, None], d)
            np.maximum(lower, np.maximum(t, d, out=t).max(axis=0), out=lower)
            np.minimum(upper, np.add(e[:, None], d, out=t).min(axis=0), out=upper)
            del t, d, D
        size = min(2 * size, _batch_size(n))
    ids = np.flatnonzero(known)
    return Vector.from_coo(ids, ecc[ids], dtype=dtype, size=n, name="eccentricity")


def _eccentricities(G, *, greatest, ties):
    """Eccentricities that hold every extreme one: of few nodes where the bounds apply, or all."""
    if not G.is_directed() and G._A.dtype.np_type.kind in "biu":
        return _bounded_eccentricity(G, greatest=greatest, ties=ties)
    return eccentricity(G)


def diameter(G, *, weighted=True):
    """The greatest eccentricity.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G, weighted=weighted)
    return _eccentricities(G, greatest=True, ties=False).reduce(monoid.max).get()


def approximate_diameter(G, source=None, *, weighted=True):
    """A lower bound of the `diameter`, which is at most twice as great.

    It is the greatest length from a node farthest from `source`, by default the first node. In a
    directed graph it is the greater of two: to a node farthest from `source`, and from one farthest
    to it. So it takes two searches, or four. Raises as `eccentricity` does.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G, weighted=weighted)
    if len(G) == 0:
        raise PointlessConcept("Cannot compute the diameter of a null graph.")
    if source is None:
        source = next(iter(G))
    R = reverse(G)
    bounds = []
    for one_way, back in [(G, R), (R, G)] if G.is_directed() else [(G, G)]:
        farthest = _lengths_to_all(one_way, source).to_dense().argmax()
        [node] = G.list_to_keys([farthest])
        bounds.append(_lengths_to_all(back, node).reduce(monoid.max).get())
    return max(bounds)


def _lengths_to_all(G, node):
    lengths = distance_from(G, [node])
    if lengths.nvals != len(G):
        raise not_connected(G)
    return lengths


def radius(G, *, weighted=True):
    """The least eccentricity.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G, weighted=weighted)
    return _eccentricities(G, greatest=False, ties=False).reduce(monoid.min).get()


def periphery(G, *, weighted=True):
    """The eccentricity of each node whose eccentricity is the diameter, by row number.

    `G.vector_to_dict` gives the result by label.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G, weighted=weighted)
    ecc = _eccentricities(G, greatest=True, ties=True)
    return select.valueeq(ecc, ecc.reduce(monoid.max).get()).new(name="periphery")


def center(G, *, weighted=True):
    """The eccentricity of each node whose eccentricity is the radius, by row number.

    `G.vector_to_dict` gives the result by label.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G, weighted=weighted)
    ecc = _eccentricities(G, greatest=False, ties=True)
    return select.valueeq(ecc, ecc.reduce(monoid.min).get()).new(name="center")


def harmonic_diameter(G, *, weighted=True):
    """`n (n - 1)` over the sum of `1 / d` for the lengths `d` between nodes, except a `d` of 0.

    Infinite when there is no such length, NaN for a graph of fewer than two nodes.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G, weighted=weighted)
    n = len(G)
    if (total := harmonic_centrality(G).reduce(monoid.plus).get(0)) != 0:
        return n * (n - 1) / total
    return math.inf if n > 1 else math.nan
