from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import nbunch_keys

__all__ = ["harmonic_centrality"]


def harmonic_centrality(G, nbunch=None, distance=None, sources=None):
    G = to_graph(G, weight=distance)
    keys = nbunch_keys(G, nbunch, unique=True)
    sources = nbunch_keys(G, sources, unique=True)
    try:
        result = algorithms.harmonic_centrality(G, keys, sources, weighted=True)
    except algorithms.exceptions.Unbounded as e:
        # What NetworkX's Dijkstra raises on a negative cycle.
        raise ValueError("Contradictory paths found:", "negative weights?") from e
    scores = G.vector_to_dict(result)
    # A dict over `nbunch` alone, with NetworkX's integer 0 for a node no source reaches.
    return {key: scores.get(key, 0) for key in (G if keys is None else keys)}
