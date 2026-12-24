from collections.abc import Collection

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._labels import check_many
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import networkx_errors, should_run
from .betweenness import _edge_dict, _rescale

__all__ = ["betweenness_centrality_subset", "edge_betweenness_centrality_subset"]


def _nodes_read_twice(bound):
    """With some weights NetworkX has to answer after all, which only the search here finds out."""
    if bound["weight"] is not None:
        for name in ("sources", "targets"):
            if not isinstance(bound[name], Collection):
                return f"NetworkX could not read the iterator `{name}` again if it had to"
    return None


def _present(G, targets):
    """The targets that `G` has, once each, which is how NetworkX counts them."""
    check_many(G._key_to_id, targets)
    return [node for node in dict.fromkeys(targets) if node in G._key_to_id]


@should_run(_nodes_read_twice)
@networkx_errors()
def betweenness_centrality_subset(
    G, sources, targets, normalized=False, weight=None, *, chunksize="256 MiB"
):
    G = to_graph(G, weight=weight)
    result = algorithms.betweenness_centrality(
        G,
        sources,
        _present(G, targets),
        weighted=weight is not None,
        chunksize=chunksize,
    )
    # NetworkX rescales as for every source and target, without endpoints.
    return G.vector_to_dict(_rescale(G, result, normalized, False), fill_value=0.0)


@should_run(_nodes_read_twice)
@networkx_errors()
def edge_betweenness_centrality_subset(
    G, sources, targets, normalized=False, weight=None, *, chunksize="256 MiB"
):
    G = to_graph(G, weight=weight)
    result = algorithms.edge_betweenness_centrality(
        G,
        sources,
        _present(G, targets),
        weighted=weight is not None,
        chunksize=chunksize,
    )
    return _edge_dict(G, _rescale(G, result, normalized))
