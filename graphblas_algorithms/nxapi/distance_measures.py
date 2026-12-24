import math

from graphblas import select

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph, to_undirected_graph

from ._utils import can_run, nbunch_keys, needs_positive_weights, networkx_errors, should_run
from .exception import NetworkXError

__all__ = [
    "center",
    "diameter",
    "eccentricity",
    "effective_graph_resistance",
    "harmonic_diameter",
    "kemeny_constant",
    "periphery",
    "radius",
    "resistance_distance",
]

# `usebounds` is not read: the algorithms use bounds whenever they are exact.


def _disconnected(G):
    if G.is_directed():
        return NetworkXError(
            "Found infinite path length because the digraph is not strongly connected"
        )
    return NetworkXError("Found infinite path length because the graph is not connected")


def _answer(G, kernel, *args, **kwargs):
    """`kernel(G, *args, **kwargs)`, raising NetworkX's errors."""
    with networkx_errors(dijkstra=True):
        try:
            return kernel(G, *args, **kwargs)
        except algorithms.exceptions.NoPath as e:
            raise _disconnected(G) from e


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
        result = _answer(G, algorithms.eccentricity, keys, weighted=True)
        ecc = G.vector_to_dict(result, nodes=keys)
    else:
        ecc = {key: _greatest_length(G, sp, key) for key in (G if keys is None else keys)}
    return ecc[v] if v in G else ecc


def diameter(G, e=None, usebounds=False, weight=None):
    if e is not None:
        return max(e.values())
    return _answer(to_graph(G, weight=weight), algorithms.diameter, weighted=True)


def radius(G, e=None, usebounds=False, weight=None):
    if e is not None:
        return min(e.values())
    return _answer(to_graph(G, weight=weight), algorithms.radius, weighted=True)


def periphery(G, e=None, usebounds=False, weight=None):
    if e is not None:
        diameter = max(e.values())
        return [v for v in e if e[v] == diameter]
    G = to_graph(G, weight=weight)
    return G.vector_to_list(_answer(G, algorithms.periphery, weighted=True))


def center(G, e=None, usebounds=False, weight=None):
    if e is not None:
        radius = min(e.values())
        return [v for v in e if e[v] == radius]
    G = to_graph(G, weight=weight)
    return G.vector_to_list(_answer(G, algorithms.center, weighted=True))


def harmonic_diameter(G, sp=None, *, weight=None):
    G = to_graph(G, weight=weight)
    if sp is None:
        return _answer(G, algorithms.harmonic_diameter, weighted=True)
    n = len(G)
    if total := sum(1 / d for key in G for d in _lengths_from(sp, key).values() if d != 0):
        return n * (n - 1) / total
    return math.inf if n > 1 else math.nan


def _resistances(bound):
    # NetworkX's error for a resistance of 0 is raised below.
    return needs_positive_weights(bound, zero=bound["invert_weight"])


def _without_zeros(G):
    """`G` without its edges of weight 0, which carry nothing."""
    if G._weight is None:
        return G
    return G._of(select.valuene(G._A, 0).new(), G._weight, G._key_to_id)


def _refuse_zeros(G):
    if (G._A.to_coo(rows=False, columns=False)[2] == 0).any():
        raise ZeroDivisionError("division by zero")


@can_run(_resistances)
@networkx_errors()
def resistance_distance(G, nodeA=None, nodeB=None, weight=None, invert_weight=True):
    G = to_undirected_graph(G, weight=weight)
    if len(G) == 0:
        raise NetworkXError("Graph G must contain at least one node.")
    if not invert_weight:
        G = _without_zeros(G)
    if not algorithms.is_connected(G):
        raise NetworkXError("Graph G must be strongly connected.")
    if nodeA is not None and nodeA not in G:
        raise NetworkXError("Node A is not in graph G.")
    if nodeB is not None and nodeB not in G:
        raise NetworkXError("Node B is not in graph G.")
    weighted = weight is not None
    if weighted and invert_weight:
        _refuse_zeros(G)
    options = {"conductance": not invert_weight}
    if nodeA is not None and nodeB is not None:
        # In exact arithmetic it takes no more steps than nodes. Rounding can take many more, or
        # never get there, if weights differ by many orders of magnitude.
        dense_fits = len(G) <= 10_000  # in about 1 GiB
        options["max_iter"] = (2 if dense_fits else 10) * len(G) + 100
        try:
            r = algorithms.effective_resistance(
                G, nodeA, nodeB, weighted=weighted, tol=1e-12, **options
            )
            return float(r)
        except algorithms.exceptions.ConvergenceFailure:
            if not dense_fits:
                raise
            del options["max_iter"]
    R = algorithms.all_pairs_effective_resistance(G, weighted=weighted, **options)
    if nodeA is not None and nodeB is not None:
        return R.get(*G.list_to_ids([nodeA, nodeB]))
    if nodeA is None and nodeB is None:
        return G.matrix_to_dicts(R)
    node = nodeB if nodeA is None else nodeA
    return G.vector_to_dict(R[G._key_to_id[node], :])


@can_run(_resistances)
@networkx_errors()
def effective_graph_resistance(G, weight=None, invert_weight=True):
    G = to_undirected_graph(G, weight=weight)
    if len(G) == 0:
        raise NetworkXError("Graph G must contain at least one node.")
    if not invert_weight:
        G = _without_zeros(G)
    if not algorithms.is_connected(G):
        return math.inf
    if weight is not None and invert_weight:
        _refuse_zeros(G)
    return algorithms.effective_graph_resistance(G, weighted=True, conductance=not invert_weight)


def _weights_of_0(bound):
    """Leave them to NetworkX, which has a number even if they alone hold the graph together."""
    weight = bound["weight"]
    if weight is not None and any(w == 0 for *_, w in bound["G"].edges(data=weight)):
        return "an edge of weight 0 is as no edge here, and NetworkX may have another answer"
    return None


@should_run(_weights_of_0)
@networkx_errors()
def kemeny_constant(G, *, weight=None):
    G = _without_zeros(to_undirected_graph(G, weight=weight))
    if len(G) == 0:
        raise NetworkXError("Graph G must contain at least one node.")
    if not algorithms.is_connected(G):
        raise NetworkXError("Graph G must be connected.")
    if G.get_property("has_negative_edges+"):
        raise NetworkXError("The weights of graph G must be nonnegative.")
    return algorithms.kemeny_constant(G, weighted=True)
