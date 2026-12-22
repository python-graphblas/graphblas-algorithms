import math

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import nbunch_keys
from .exception import NetworkXError, NetworkXPointlessConcept

__all__ = ["center", "diameter", "eccentricity", "harmonic_diameter", "periphery", "radius"]

# `usebounds` is not read: the algorithms use bounds whenever they are exact.


def _disconnected(G):
    if G.is_directed():
        return NetworkXError(
            "Found infinite path length because the digraph is not strongly connected"
        )
    return NetworkXError("Found infinite path length because the graph is not connected")


def _answer(G, kernel, *args):
    """`kernel(G, *args)`, raising NetworkX's errors."""
    try:
        return kernel(G, *args)
    except algorithms.exceptions.PointlessConcept as e:
        raise NetworkXPointlessConcept(*e.args) from e
    except algorithms.exceptions.NoPath as e:
        raise _disconnected(G) from e
    except algorithms.exceptions.Unbounded as e:
        # What NetworkX's Dijkstra raises on a negative cycle.
        raise ValueError("Contradictory paths found:", "negative weights?") from e


def _lengths_from(sp, key):
    """The lengths from `key` in `sp`, a caller's precomputed lengths by source and target."""
    try:
        return dict(sp[key])
    except TypeError as e:
        raise NetworkXError('Format of "sp" is invalid.') from e


def _greatest_length(G, sp, key):
    lengths = _lengths_from(sp, key)
    if len(lengths) != len(G):
        raise _disconnected(G)
    return max(lengths.values())


def eccentricity(G, v=None, sp=None, weight=None):
    G = to_graph(G, weight=weight)
    keys = nbunch_keys(G, v, unique=True)
    if sp is None or len(G) == 0:
        ecc = G.vector_to_dict(_answer(G, algorithms.eccentricity, keys))
    else:
        ecc = {key: _greatest_length(G, sp, key) for key in (G if keys is None else keys)}
    return ecc[v] if v in G else ecc


def diameter(G, e=None, usebounds=False, weight=None):
    if e is not None:
        return max(e.values())
    return _answer(to_graph(G, weight=weight), algorithms.diameter)


def radius(G, e=None, usebounds=False, weight=None):
    if e is not None:
        return min(e.values())
    return _answer(to_graph(G, weight=weight), algorithms.radius)


def periphery(G, e=None, usebounds=False, weight=None):
    if e is not None:
        diameter = max(e.values())
        return [v for v in e if e[v] == diameter]
    G = to_graph(G, weight=weight)
    return G.vector_to_list(_answer(G, algorithms.periphery))


def center(G, e=None, usebounds=False, weight=None):
    if e is not None:
        radius = min(e.values())
        return [v for v in e if e[v] == radius]
    G = to_graph(G, weight=weight)
    return G.vector_to_list(_answer(G, algorithms.center))


def harmonic_diameter(G, sp=None, *, weight=None):
    G = to_graph(G, weight=weight)
    if sp is None:
        return _answer(G, algorithms.harmonic_diameter)
    n = len(G)
    if total := sum(1 / d for key in G for d in _lengths_from(sp, key).values() if d != 0):
        return n * (n - 1) / total
    return math.inf if n > 1 else math.nan
