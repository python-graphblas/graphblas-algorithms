from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import unsupported

__all__ = ["load_centrality"]


@unsupported("weight")
def newman_betweenness_centrality(G, v=None, cutoff=None, normalized=True, weight=None):
    G = to_graph(G)
    n = len(G)
    result = algorithms.load_centrality(G, cutoff=cutoff or None)
    if normalized and n > 2:
        result << result * (1 / ((n - 1) * (n - 2)))
    if v is None:
        return G.vector_to_nodemap(result, fill_value=0.0)
    return result.get(G._key_to_id[v], 0.0) if v in G._key_to_id else 0.0


load_centrality = newman_betweenness_centrality  # NetworkX dispatches it by the longer name
