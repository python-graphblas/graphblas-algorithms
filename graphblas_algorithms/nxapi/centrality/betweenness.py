from graphblas import Matrix, binary

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.centrality.betweenness import (
    _BYTES_PER_PAIR,
    _EDGE_BYTES_PER_PAIR,
)
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, normalize_chunksize

__all__ = ["betweenness_centrality", "edge_betweenness_centrality"]


def _unweighted_every_source(name):
    def hook(bound):
        # The walk counts paths and never reads an edge's value.
        if bound.get("weight") is not None:
            return f"{name} is unweighted here; networkx serves weights"
        # NetworkX samples `k` sources with its own random state, and its tests pin which.
        if (k := bound.get("k")) is not None and k != len(bound["G"]):
            return f"{name} does not sample `k` sources; networkx serves it"
        return None

    return hook


_node_rule = _unweighted_every_source("betweenness_centrality")
_edge_rule = _unweighted_every_source("edge_betweenness_centrality")


@can_run(_node_rule)
def betweenness_centrality(
    G, k=None, normalized=True, weight=None, endpoints=False, seed=None, *, chunksize="256 MiB"
):
    # Every argument, as `can_run` binds them, so the rule sees here what it sees there.
    bound = {
        "G": G,
        "k": k,
        "normalized": normalized,
        "weight": weight,
        "endpoints": endpoints,
        "seed": seed,
    }
    if (reason := _node_rule(bound)) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    n = len(G)
    # The bytes a node holds for each source at the walk's peak; None is every source at once.
    chunksize = normalize_chunksize(chunksize, _BYTES_PER_PAIR * n, n)
    result = algorithms.betweenness_centrality(
        G, endpoints=endpoints, chunksize=n if chunksize is None else chunksize
    )
    # NetworkX's rescale when every node is a source; `N` is the targets a path through a node
    # can have.
    N = n if endpoints else n - 1
    if N >= 2 and (normalized or not G.is_directed()):
        # An undirected graph counts each pair from both ends.
        result << result * (1 / (N * (N - 1)) if normalized else 0.5)
    return G.vector_to_nodemap(result, fill_value=0.0)


@can_run(_edge_rule)
def edge_betweenness_centrality(
    G, k=None, normalized=True, weight=None, seed=None, *, chunksize="256 MiB"
):
    bound = {"G": G, "k": k, "normalized": normalized, "weight": weight, "seed": seed}
    if (reason := _edge_rule(bound)) is not None:
        raise NotImplementedError(reason)
    G = to_graph(G)
    n = len(G)
    chunksize = normalize_chunksize(chunksize, _EDGE_BYTES_PER_PAIR * n, n)
    result = algorithms.edge_betweenness_centrality(
        G, chunksize=n if chunksize is None else chunksize
    )
    return _edge_dict(G, _rescale_edges(G, result, normalized))


def _rescale_edges(G, result, normalized):
    """NetworkX's rescale of edge betweenness, which counts a path's endpoints."""
    n = len(G)
    if n >= 2 and (normalized or not G.is_directed()):
        # An undirected graph counts each pair from both ends.
        result << result * (1 / (n * (n - 1)) if normalized else 0.5)
    return result


def _edge_dict(G, result):
    """`result`'s values by edge, as `G.edges()` names them, 0.0 at an edge it has no entry at.

    An undirected edge is named once, from its end first in node order. The edges come by
    their first ends in node order, then by their second ends in node order.
    """
    edges = G.get_property("A" if G.is_directed() else "U+")
    values = Matrix(float, edges.nrows, edges.ncols)
    values(edges.S) << 0.0
    values(binary.plus, mask=edges.S) << result
    rows, cols, values = values.to_coo()
    id_to_key = G.id_to_key
    return {
        (id_to_key[row], id_to_key[col]): value
        for row, col, value in zip(rows.tolist(), cols.tolist(), values.tolist(), strict=True)
    }
