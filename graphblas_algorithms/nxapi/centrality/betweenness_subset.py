from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._utils import check_many
from graphblas_algorithms.classes.digraph import to_graph

from .betweenness import _answer, _edge_dict, _rescale

__all__ = ["betweenness_centrality_subset", "edge_betweenness_centrality_subset"]


def _present(G, targets):
    """The targets that `G` has, once each, which is how NetworkX counts them."""
    check_many(G._key_to_id, targets)
    return [node for node in dict.fromkeys(targets) if node in G._key_to_id]


def betweenness_centrality_subset(
    G, sources, targets, normalized=False, weight=None, *, chunksize="256 MiB"
):
    G = to_graph(G, weight=weight)
    result = _answer(
        algorithms.betweenness_centrality,
        G,
        sources,
        _present(G, targets),
        weighted=weight is not None,
        chunksize=chunksize,
    )
    # NetworkX rescales as for every source and target, without endpoints.
    return G.vector_to_nodemap(_rescale(G, result, normalized, False), fill_value=0.0)


def edge_betweenness_centrality_subset(
    G, sources, targets, normalized=False, weight=None, *, chunksize="256 MiB"
):
    G = to_graph(G, weight=weight)
    result = _answer(
        algorithms.edge_betweenness_centrality,
        G,
        sources,
        _present(G, targets),
        weighted=weight is not None,
        chunksize=chunksize,
    )
    return _edge_dict(G, _rescale(G, result, normalized))
