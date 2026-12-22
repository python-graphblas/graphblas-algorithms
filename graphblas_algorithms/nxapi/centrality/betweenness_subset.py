from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import unsupported
from .betweenness import _edge_dict, _rescale

__all__ = ["betweenness_centrality_subset", "edge_betweenness_centrality_subset"]


@unsupported("weight")
def betweenness_centrality_subset(
    G, sources, targets, normalized=False, weight=None, *, chunksize="256 MiB"
):
    G = to_graph(G)
    result = algorithms.betweenness_centrality_subset(G, sources, targets, chunksize=chunksize)
    # NetworkX rescales as for every source and target, without endpoints.
    return G.vector_to_nodemap(_rescale(G, result, normalized, False), fill_value=0.0)


@unsupported("weight")
def edge_betweenness_centrality_subset(
    G, sources, targets, normalized=False, weight=None, *, chunksize="256 MiB"
):
    G = to_graph(G)
    result = algorithms.edge_betweenness_centrality_subset(G, sources, targets, chunksize=chunksize)
    return _edge_dict(G, _rescale(G, result, normalized))
