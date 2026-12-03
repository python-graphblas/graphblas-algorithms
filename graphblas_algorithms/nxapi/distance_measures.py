from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import can_run, nbunch_keys
from .exception import NetworkXError

__all__ = ["center", "diameter", "eccentricity", "harmonic_diameter", "periphery", "radius"]


def _without_sp_on_nodes(bound):
    # Rebuilding a matrix from the caller's dict would cost more than the walks it saves. The
    # null graph's answer is NetworkX's own, whatever `sp` holds.
    if bound.get("sp") is not None and len(bound["G"]) > 0:
        return "eccentricity does not read a precomputed `sp`; networkx serves it"
    return None


def _networkx_on_the_null_graph(name, G, **kwargs):
    """NetworkX's own answer for a null graph like `G`: it differs between NetworkX's versions.

    NetworkX 3.6 answers with an empty dict or a ValueError, and later versions with
    NetworkXPointlessConcept, except `usebounds` with a ValueError. A null graph holds nothing
    to convert or walk, so the installed NetworkX is asked directly.
    """
    import networkx as nx

    null = nx.DiGraph() if G.is_directed() else nx.Graph()
    return getattr(nx, name)(null, backend="networkx", **kwargs)


def _without_sp(bound):
    # As for eccentricity's `sp`.
    if bound.get("sp") is not None:
        return "harmonic_diameter does not read a precomputed `sp`; networkx serves it"
    return None


def _answer(G, kernel, *args, **kwargs):
    """`kernel(G, ...)`, raising what NetworkX raises where a length is infinite or unbounded."""
    try:
        return kernel(G, *args, **kwargs)
    except algorithms.exceptions.NoPath as e:
        if kwargs.get("usebounds") is True and not G.is_directed():
            # The message of the bounding search that `usebounds` selects in NetworkX.
            message = "Cannot compute metric because graph is not connected."
        elif G.is_directed():
            message = "Found infinite path length because the digraph is not strongly connected"
        else:
            message = "Found infinite path length because the graph is not connected"
        raise NetworkXError(message) from e
    except algorithms.exceptions.Unbounded as e:
        # What NetworkX's Dijkstra raises on a negative cycle.
        raise ValueError("Contradictory paths found:", "negative weights?") from e


def _in_node_order(G, v):
    chosen = G.vector_to_set(v)
    return [key for key in G if key in chosen]


def _extreme_nodes(e, pick):
    target = pick(e.values())
    return [v for v in e if e[v] == target]


@can_run(_without_sp_on_nodes)
def eccentricity(G, v=None, sp=None, weight=None):
    if len(G) == 0:
        return _networkx_on_the_null_graph("eccentricity", G, v=v, sp=sp, weight=weight)
    if (reason := _without_sp_on_nodes({"G": G, "sp": sp})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight=weight)
    keys = nbunch_keys(G, v, unique=True)
    ecc = G.vector_to_dict(_answer(G, algorithms.eccentricity, keys))
    if v in G:
        return ecc[v]
    return {key: ecc[key] for key in (G if keys is None else keys)}


def diameter(G, e=None, usebounds=False, weight=None):
    if len(G) == 0:
        return _networkx_on_the_null_graph("diameter", G, e=e, usebounds=usebounds, weight=weight)
    if e is not None:
        return max(e.values())
    G = to_graph(G, weight=weight)
    return _answer(G, algorithms.diameter, usebounds=usebounds is True)


def radius(G, e=None, usebounds=False, weight=None):
    if len(G) == 0:
        return _networkx_on_the_null_graph("radius", G, e=e, usebounds=usebounds, weight=weight)
    if e is not None:
        return min(e.values())
    G = to_graph(G, weight=weight)
    return _answer(G, algorithms.radius, usebounds=usebounds is True)


def periphery(G, e=None, usebounds=False, weight=None):
    if len(G) == 0:
        return _networkx_on_the_null_graph("periphery", G, e=e, usebounds=usebounds, weight=weight)
    if e is not None:
        return _extreme_nodes(e, max)
    G = to_graph(G, weight=weight)
    return _in_node_order(G, _answer(G, algorithms.periphery, usebounds=usebounds is True))


def center(G, e=None, usebounds=False, weight=None):
    if len(G) == 0:
        return _networkx_on_the_null_graph("center", G, e=e, usebounds=usebounds, weight=weight)
    if e is not None:
        return _extreme_nodes(e, min)
    G = to_graph(G, weight=weight)
    return _in_node_order(G, _answer(G, algorithms.center, usebounds=usebounds is True))


@can_run(_without_sp)
def harmonic_diameter(G, sp=None, *, weight=None):
    if (reason := _without_sp({"sp": sp})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight=weight)
    return _answer(G, algorithms.harmonic_diameter)
