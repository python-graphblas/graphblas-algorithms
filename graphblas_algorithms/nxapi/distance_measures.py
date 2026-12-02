from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import can_run, check_dijkstra_weights, nbunch_keys
from .exception import NetworkXError

__all__ = ["center", "diameter", "eccentricity", "harmonic_diameter", "periphery", "radius"]


def _with_nodes(bound):
    # NetworkX 3.6 answers the null graph with an empty dict or a ValueError, 3.7 with
    # NetworkXPointlessConcept, and `usebounds` with a ValueError; each version answers its own.
    if len(bound["G"]) == 0:
        return "NetworkX's answer for the null graph depends on its version; networkx serves it"
    return None


def _with_nodes_without_sp(bound):
    # Rebuilding a matrix from the caller's dict would cost more than the walks it saves.
    if bound.get("sp") is not None:
        return "eccentricity does not read a precomputed `sp`; networkx serves it"
    return _with_nodes(bound)


def _without_sp(bound):
    # As for eccentricity's `sp`.
    if bound.get("sp") is not None:
        return "harmonic_diameter does not read a precomputed `sp`; networkx serves it"
    return None


def _answer(G, kernel, *args, **kwargs):
    """`kernel(G, ...)`, raising what NetworkX raises where a length is infinite."""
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


def _in_node_order(G, v):
    chosen = G.vector_to_set(v)
    return [key for key in G if key in chosen]


def _extreme_nodes(e, pick):
    target = pick(e.values())
    return [v for v in e if e[v] == target]


@can_run(_with_nodes_without_sp)
def eccentricity(G, v=None, sp=None, weight=None):
    if (reason := _with_nodes_without_sp({"G": G, "sp": sp})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight=weight)
    check_dijkstra_weights(G, "eccentricity")
    keys = nbunch_keys(G, v, unique=True)
    ecc = G.vector_to_dict(_answer(G, algorithms.eccentricity, keys))
    if v in G:
        return ecc[v]
    return {key: ecc[key] for key in (G if keys is None else keys)}


@can_run(_with_nodes)
def diameter(G, e=None, usebounds=False, weight=None):
    if (reason := _with_nodes({"G": G})) is not None:
        raise NotImplementedError(reason)
    if e is not None:
        return max(e.values())
    G = to_graph(G, weight=weight)
    check_dijkstra_weights(G, "diameter")
    return _answer(G, algorithms.diameter, usebounds=usebounds is True)


@can_run(_with_nodes)
def radius(G, e=None, usebounds=False, weight=None):
    if (reason := _with_nodes({"G": G})) is not None:
        raise NotImplementedError(reason)
    if e is not None:
        return min(e.values())
    G = to_graph(G, weight=weight)
    check_dijkstra_weights(G, "radius")
    return _answer(G, algorithms.radius, usebounds=usebounds is True)


@can_run(_with_nodes)
def periphery(G, e=None, usebounds=False, weight=None):
    if (reason := _with_nodes({"G": G})) is not None:
        raise NotImplementedError(reason)
    if e is not None:
        return _extreme_nodes(e, max)
    G = to_graph(G, weight=weight)
    check_dijkstra_weights(G, "periphery")
    return _in_node_order(G, _answer(G, algorithms.periphery, usebounds=usebounds is True))


@can_run(_with_nodes)
def center(G, e=None, usebounds=False, weight=None):
    if (reason := _with_nodes({"G": G})) is not None:
        raise NotImplementedError(reason)
    if e is not None:
        return _extreme_nodes(e, min)
    G = to_graph(G, weight=weight)
    check_dijkstra_weights(G, "center")
    return _in_node_order(G, _answer(G, algorithms.center, usebounds=usebounds is True))


@can_run(_without_sp)
def harmonic_diameter(G, sp=None, *, weight=None):
    if (reason := _without_sp({"sp": sp})) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G, weight=weight)
    check_dijkstra_weights(G, "harmonic_diameter")
    return _answer(G, algorithms.harmonic_diameter)
