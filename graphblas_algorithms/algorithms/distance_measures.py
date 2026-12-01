import math

import numpy as np
from graphblas import Vector, monoid, select

from .centrality.harmonic import harmonic_centrality
from .exceptions import NoPath, PointlessConcept, Unbounded
from .shortest_paths._distance_batches import _batch_size, distance_batches

__all__ = [
    "center",
    "diameter",
    "eccentricity",
    "harmonic_diameter",
    "periphery",
    "radius",
]


def eccentricity(G, nodes=None, *, first=None):
    """The greatest length from each node of `nodes` to any node, by node id.

    `nodes` is a list of distinct node keys, or None for every node. Raises NoPath when one of
    them does not reach every node, so that its greatest length is infinite, or Unbounded on a
    negative cycle: whichever a walk from one node at a time in that order meets first, or a
    walk from `first` alone when it is given.
    """
    n = len(G)
    if n == 0:
        raise PointlessConcept("Cannot compute eccentricity of a null graph.")
    result = None
    try:
        for ids, D in distance_batches(G, nodes):
            # A row holds `n` entries when its source reaches every node.
            if D.nvals != D.nrows * n:
                raise NoPath("Found infinite path length")
            if result is None:
                result = Vector(D.dtype, n, name="eccentricity")
            result[ids] << D.reduce_rowwise(monoid.max)
    except Unbounded:
        # A batch raises for a cycle any of its sources reaches; NetworkX walks one source at a
        # time and raises at the first that misses a node or meets the cycle.
        for source in [first] if first is not None else (G if nodes is None else nodes):
            [(_ids, D)] = distance_batches(G, [source])
            if D.nvals != n:
                raise NoPath("Found infinite path length") from None
        raise
    return Vector(int, n, name="eccentricity") if result is None else result


def _bounded_eccentricity(G, *, greatest, ties):
    """The eccentricities of enough nodes of an undirected `G` to hold every extreme one.

    A walk from `s` bounds the eccentricity of each node `i` at length `d` from it:
    `max(d, ecc(s) - d) <= ecc(i) <= ecc(s) + d` (Takes and Kosters). Nodes are walked from, in
    batches that double, until no other node's bounds allow an eccentricity beyond the greatest
    (or least) one found, or with `ties`, equal to it. Exact when the lengths are integers.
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
                raise NoPath("Found infinite path length")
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


def _eccentricities(G, usebounds, *, greatest, ties):
    """Every eccentricity, or with `usebounds` where the bounds hold, enough of them."""
    if not usebounds or G.is_directed():
        return eccentricity(G)
    if G._A.dtype.np_type.kind in "biu":
        return _bounded_eccentricity(G, greatest=greatest, ties=ties)
    # NetworkX's bounded search walks first from a node of greatest degree, so that walk decides
    # what a graph in pieces with a negative cycle raises.
    degrees = G.get_property("degrees+").to_dense(fill_value=0)
    return eccentricity(G, first=G.id_to_key[int(degrees.argmax())])


def diameter(G, *, usebounds=False):
    """The greatest eccentricity.

    With `usebounds`, an undirected graph whose lengths are integers is walked from as few
    nodes as the bounds allow; otherwise from every node.
    """
    return _eccentricities(G, usebounds, greatest=True, ties=False).reduce(monoid.max).get()


def radius(G, *, usebounds=False):
    """The least eccentricity; `usebounds` as for `diameter`."""
    return _eccentricities(G, usebounds, greatest=False, ties=False).reduce(monoid.min).get()


def periphery(G, *, usebounds=False):
    """The eccentricity of each node whose eccentricity is the diameter, by node id.

    `usebounds` as for `diameter`.
    """
    ecc = _eccentricities(G, usebounds, greatest=True, ties=True)
    return select.valueeq(ecc, ecc.reduce(monoid.max).get()).new(name="periphery")


def center(G, *, usebounds=False):
    """The eccentricity of each node whose eccentricity is the radius, by node id.

    `usebounds` as for `diameter`.
    """
    ecc = _eccentricities(G, usebounds, greatest=False, ties=True)
    return select.valueeq(ecc, ecc.reduce(monoid.min).get()).new(name="center")


def harmonic_diameter(G):
    """`n (n - 1)` over the sum of `1 / d` for the lengths `d` between nodes, except a `d` of 0.

    Infinite when there is no such length, NaN for a graph of fewer than two nodes.
    """
    n = len(G)
    if (total := harmonic_centrality(G).reduce(monoid.plus).get(0)) != 0:
        return n * (n - 1) / total
    return math.inf if n > 1 else math.nan
