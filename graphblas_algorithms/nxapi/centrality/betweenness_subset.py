from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .betweenness import _by_weight, _edge_dict, _rescale

__all__ = ["betweenness_centrality_subset", "edge_betweenness_centrality_subset"]


def betweenness_centrality_subset(
    G, sources, targets, normalized=False, weight=None, *, chunksize="256 MiB"
):
    G = to_graph(G, weight=weight)
    result = _by_weight(
        algorithms.betweenness_centrality_subset, G, sources, targets, weight, chunksize=chunksize
    )
    # NetworkX rescales as for every source and target, without endpoints.
    return G.vector_to_nodemap(_rescale(G, result, normalized, False), fill_value=0.0)


def edge_betweenness_centrality_subset(
    G, sources, targets, normalized=False, weight=None, *, chunksize="256 MiB"
):
    G = to_graph(G, weight=weight)
    result = _by_weight(
        algorithms.edge_betweenness_centrality_subset,
        G,
        sources,
        targets,
        weight,
        chunksize=chunksize,
    )
    return _edge_dict(G, _rescale(G, result, normalized))
