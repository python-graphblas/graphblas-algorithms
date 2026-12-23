from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import nbunch_keys, networkx_errors

__all__ = ["harmonic_centrality"]


def harmonic_centrality(G, nbunch=None, distance=None, sources=None):
    G = to_graph(G, weight=distance)
    keys = nbunch_keys(G, nbunch, unique=True)
    sources = nbunch_keys(G, sources, unique=True)
    with networkx_errors(dijkstra=True):
        result = algorithms.harmonic_centrality(G, keys, sources, weighted=True)
    scores = G.vector_to_dict(result)
    # A dict over `nbunch` alone, with NetworkX's integer 0 for a node no source reaches.
    return {key: scores.get(key, 0) for key in (G if keys is None else keys)}
