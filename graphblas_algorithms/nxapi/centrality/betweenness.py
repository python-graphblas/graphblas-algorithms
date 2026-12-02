import math

from graphblas import Matrix, Vector, binary
from networkx.utils import create_py_random_state

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.centrality.betweenness import (
    _BYTES_PER_PAIR,
    _EDGE_BYTES_PER_PAIR,
)
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, normalize_chunksize

__all__ = ["betweenness_centrality", "edge_betweenness_centrality"]


def _unweighted(name):
    def hook(bound):
        # The walk counts paths and never reads an edge's value.
        if bound.get("weight") is not None:
            return f"{name} is unweighted here; networkx serves weights"
        return None

    return hook


_node_rule = _unweighted("betweenness_centrality")
_edge_rule = _unweighted("edge_betweenness_centrality")


def _sample(G, k, seed):
    """The `k` sources NetworkX draws: `seed.sample(list(G.nodes()), k)`, in node order.

    NetworkX's `py_random_state` wraps outside its dispatch, so through it `seed` is the random
    state NetworkX itself would draw from; a direct call may pass an int or None.
    """
    return create_py_random_state(seed).sample(list(G), k)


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
    if k == n:
        k = None  # NetworkX takes every node then, and draws nothing
    sources = None if k is None else _sample(G, k, seed)
    result = algorithms.betweenness_centrality(
        G, sources, endpoints=endpoints, chunksize=n if chunksize is None else chunksize
    )
    result = _rescale(G, result, normalized, endpoints, sources)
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
    # Unlike the nodes' version, NetworkX draws here even when `k` is every node.
    sources = None if k is None else _sample(G, k, seed)
    result = algorithms.edge_betweenness_centrality(
        G, sources, chunksize=n if chunksize is None else chunksize
    )
    return _edge_dict(G, _rescale(G, result, normalized, sources=sources))


def _rescale(G, result, normalized, endpoints=True, sources=None):
    """NetworkX's `_rescale`, each scale computed as it computes it; edges count endpoints.

    `sources` is the sample, or None for every node. A Python float scale that NetworkX's
    arithmetic makes NaN, or a `k` of 0 that it divides by, gives the same here.
    """
    k = None if sources is None else len(sources)
    # `N` is the targets a path through a node can have.
    N = len(G) if endpoints else len(G) - 1
    if N < 2:
        return result
    K_source = N if k is None else k
    # An undirected graph counts each pair from both ends.
    correction = 1 if G.is_directed() else 2
    if k is None or endpoints:
        scale = 1 / (K_source * (N - 1)) if normalized else N / (K_source * correction)
        if scale != 1:
            result << result * scale
        return result
    # A sampled source is no target of its own paths, so it is scaled by one source fewer.
    if normalized:
        scale_source = 1 / ((K_source - 1) * (N - 1)) if K_source > 1 else math.nan
        scale_nonsource = 1 / (K_source * (N - 1))
    else:
        scale_source = N / ((K_source - 1) * correction) if K_source > 1 else math.nan
        scale_nonsource = N / (K_source * correction)
    # Each source reaches itself, so the kernel's result has an entry at each.
    is_source = Vector.from_coo(G.list_to_ids(sources), True, size=len(G))
    result(mask=is_source.S) << result * scale_source
    result(mask=~is_source.S) << result * scale_nonsource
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
