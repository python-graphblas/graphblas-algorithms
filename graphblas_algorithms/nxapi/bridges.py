import math

from graphblas import select

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import component_labels
from graphblas_algorithms.algorithms.detours import detour_lengths
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .exception import NodeNotFound

__all__ = ["bridges", "has_bridges", "local_bridges"]


def _edges(G, A):
    """The entries of a symmetric `A`, each once, as arrays of ids and as pairs of keys."""
    us, vs, _ = select.triu(A).new().to_coo(values=False)
    keys = zip(G.list_to_keys(us.tolist()), G.list_to_keys(vs.tolist()), strict=True)
    return us, vs, keys


def _bridges(G, root):
    us, _, edges = _edges(G, algorithms.bridges(G))
    if root is None:
        return list(edges)
    if root not in G:
        raise NodeNotFound(f"Root node {root} is not in graph")
    labels = component_labels(G._A)
    inside = labels[us] == labels[G._key_to_id[root]]
    return [edge for edge, keep in zip(edges, inside.tolist(), strict=True) if keep]


@not_implemented_for("directed")
def bridges(G, root=None):
    G = to_undirected_graph(G)
    yield from _bridges(G, root)


@not_implemented_for("directed")
def has_bridges(G, root=None):
    G = to_undirected_graph(G)
    return len(_bridges(G, root)) > 0


@not_implemented_for("directed")
def local_bridges(G, with_span=True, weight=None):
    with_span = with_span is True  # as NetworkX reads it
    G = to_undirected_graph(G, weight=weight if with_span else None)
    L = algorithms.local_bridges(G)
    if not with_span:
        yield from _edges(G, L)[2]
        return
    if weight is not None and L.nvals and G.get_property("min_element+").get() < 0:
        raise ValueError("Contradictory paths found:", "negative weights?")
    B = algorithms.bridges(G)
    # No path avoids a bridge, and to search for one takes the longest.
    for u, v in _edges(G, L.dup(mask=B.S))[2]:
        yield u, v, math.inf
    us, vs, edges = _edges(G, L.dup(mask=~B.S))
    spans = detour_lengths(G, us, vs, weighted=weight is not None)
    for (u, v), span in zip(edges, spans, strict=True):
        yield u, v, span
