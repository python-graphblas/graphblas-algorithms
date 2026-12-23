import math

from graphblas import select

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import Graph, to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import can_run, nbunch_keys
from .exception import NetworkXError, NetworkXPointlessConcept

__all__ = [
    "center",
    "diameter",
    "eccentricity",
    "harmonic_diameter",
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
    try:
        return kernel(G, *args, **kwargs)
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
        ecc = G.vector_to_dict(_answer(G, algorithms.eccentricity, keys, weighted=True))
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


def _needs_positive_weights(bound):
    """NetworkX also answers for negative resistances, which have no meaning here."""
    G, weight = bound["G"], bound["weight"]
    if weight is None or isinstance(G, Graph) and G._weight != weight:
        return None
    if isinstance(G, Graph):
        weights = G._A.to_coo(rows=False, columns=False)[2].tolist()
    else:
        weights = [data.get(weight, 1) for *_, data in G.edges(data=True)]
    # Of a resistance of 0, NetworkX's error is raised below. A conductance of 0 is as no edge, but
    # NetworkX has numbers for its own graphs even if they are not connected without that edge.
    zero = bound["invert_weight"] or isinstance(G, Graph)
    try:
        usable = all(0 < w < math.inf or zero and w == 0 for w in weights)
    except TypeError:  # complex numbers have no order
        usable = False
    if usable:
        return None
    return "resistance_distance needs weights that are positive and finite"


@can_run(_needs_positive_weights)
@not_implemented_for("directed")
def resistance_distance(G, nodeA=None, nodeB=None, weight=None, invert_weight=True):
    G = to_undirected_graph(G, weight=weight)
    if len(G) == 0:
        raise NetworkXError("Graph G must contain at least one node.")
    if weight is not None and not invert_weight:
        G = G._of(select.valuene(G._A, 0).new(), weight, G._key_to_id)
    if not algorithms.is_connected(G):
        raise NetworkXError("Graph G must be strongly connected.")
    if nodeA is not None and nodeA not in G:
        raise NetworkXError("Node A is not in graph G.")
    if nodeB is not None and nodeB not in G:
        raise NetworkXError("Node B is not in graph G.")
    weighted = weight is not None
    if weighted and invert_weight and (G._A.to_coo(rows=False, columns=False)[2] == 0).any():
        raise ZeroDivisionError("division by zero")
    options = {"conductance": not invert_weight}
    if nodeA is not None and nodeB is not None:
        # In exact arithmetic it takes no more steps than nodes. Rounding can take many more, or
        # never get there, if weights differ by many orders of magnitude.
        dense_fits = len(G) <= 10_000  # in about 4 GiB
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
        keys = G.id_to_key
        rows = R.to_dense().tolist()
        return {key: dict(zip(keys, row, strict=True)) for key, row in zip(keys, rows, strict=True)}
    node = nodeB if nodeA is None else nodeA
    return G.vector_to_dict(R[G._key_to_id[node], :].new())
