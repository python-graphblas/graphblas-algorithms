from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.centrality.betweenness import _BYTES_PER_PAIR
from graphblas_algorithms.algorithms.centrality.betweenness_subset import (
    _EDGE_SUBSET_BYTES_PER_PAIR,
)
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, normalize_chunksize
from .betweenness import _edge_dict, _rescale

__all__ = ["betweenness_centrality_subset", "edge_betweenness_centrality_subset"]


def _unweighted(name):
    def hook(bound):
        # The walk counts paths and never reads an edge's value.
        if bound.get("weight") is not None:
            return f"{name} is unweighted here; networkx serves weights"
        return None

    return hook


_node_rule = _unweighted("betweenness_centrality_subset")
_edge_rule = _unweighted("edge_betweenness_centrality_subset")


@can_run(_node_rule)
def betweenness_centrality_subset(
    G, sources, targets, normalized=False, weight=None, *, chunksize="256 MiB"
):
    # Every argument, as `can_run` binds them, so the rule sees here what it sees there.
    bound = {
        "G": G,
        "sources": sources,
        "targets": targets,
        "normalized": normalized,
        "weight": weight,
    }
    if (reason := _node_rule(bound)) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    n = len(G)
    chunksize = normalize_chunksize(chunksize, _BYTES_PER_PAIR * n, n)
    result = algorithms.betweenness_centrality_subset(
        G, sources, targets, chunksize=n if chunksize is None else chunksize
    )
    # NetworkX rescales as for every source and target, without endpoints.
    return G.vector_to_nodemap(_rescale(G, result, normalized, False), fill_value=0.0)


@can_run(_edge_rule)
def edge_betweenness_centrality_subset(
    G, sources, targets, normalized=False, weight=None, *, chunksize="256 MiB"
):
    bound = {
        "G": G,
        "sources": sources,
        "targets": targets,
        "normalized": normalized,
        "weight": weight,
    }
    if (reason := _edge_rule(bound)) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    n = len(G)
    chunksize = normalize_chunksize(chunksize, _EDGE_SUBSET_BYTES_PER_PAIR * n, n)
    result = algorithms.edge_betweenness_centrality_subset(
        G, sources, targets, chunksize=n if chunksize is None else chunksize
    )
    return _edge_dict(G, _rescale(G, result, normalized))
