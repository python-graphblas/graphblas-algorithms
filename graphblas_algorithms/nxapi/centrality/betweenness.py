import math

import numpy as np
from graphblas import Matrix, binary
from networkx.utils import create_py_random_state

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ..exception import NetworkXUnbounded

__all__ = ["betweenness_centrality", "edge_betweenness_centrality"]


def betweenness_centrality(
    G, k=None, normalized=True, weight=None, endpoints=False, seed=None, *, chunksize="256 MiB"
):
    G = to_graph(G, weight=weight)
    # NetworkX draws nothing when `k` is every node, though it does for edges.
    sources = None if k is None or k == len(G) else _sample(G, k, seed)
    result = _by_weight(
        algorithms.betweenness_centrality,
        G,
        sources,
        weight,
        endpoints=endpoints,
        chunksize=chunksize,
    )
    result = _rescale(G, result, normalized, endpoints, sources)
    return G.vector_to_nodemap(result, fill_value=0.0)


def edge_betweenness_centrality(
    G, k=None, normalized=True, weight=None, seed=None, *, chunksize="256 MiB"
):
    G = to_graph(G, weight=weight)
    sources = None if k is None else _sample(G, k, seed)
    result = _by_weight(
        algorithms.edge_betweenness_centrality, G, sources, weight, chunksize=chunksize
    )
    return _edge_dict(G, _rescale(G, result, normalized, sources=sources))


def _by_weight(func, G, *args, **kwargs):
    """`func` by weight unless `weight`, the last of `args`, is None."""
    *args, weight = args
    try:
        return func(G, *args, weighted=weight is not None, **kwargs)
    except algorithms.exceptions.Unbounded as e:
        raise NetworkXUnbounded("Negative cycle detected.") from e


def _sample(G, k, seed):
    """The `k` sources NetworkX draws from `seed`."""
    return create_py_random_state(seed).sample(list(G), k)


def _rescale(G, result, normalized, endpoints=True, sources=None):
    """Scale as NetworkX does; `sources` is a sample, or None. Edge scores use `endpoints=True`."""
    # `N` is the targets a path through a node can have.
    N = len(G) if endpoints else len(G) - 1
    if N < 2:
        return result
    k = N if sources is None else len(sources)
    # An undirected graph counts each pair from both ends.
    scale = 1 / (N - 1) if normalized else N if G.is_directed() else N / 2
    result << result * (scale / k)
    if sources is not None and not endpoints:
        # No path from a source passes through it, so it is scored by the other `k - 1`.
        ids = G.list_to_ids(sources)
        result(binary.times)[ids] << (k / (k - 1) if k > 1 else math.nan)
    return result


def _edge_dict(G, result):
    """`result`'s values by edge, as `G.edges()` names them, 0.0 at an edge it has no entry at.

    An undirected edge is named once, from its end first in node order.
    """
    edges = G.get_property("A" if G.is_directed() else "U+")
    values = Matrix(float, edges.nrows, edges.ncols)
    values(edges.S) << 0.0
    values(binary.plus, mask=edges.S) << result
    rows, cols, values = values.to_coo()
    ids = np.fromiter(G._key_to_id.values(), np.int64, len(G))
    if not G.is_directed() and (ids[1:] < ids[:-1]).any():
        place = np.argsort(ids)  # of each id in node order
        swap = place[rows] > place[cols]
        rows, cols = np.where(swap, cols, rows), np.where(swap, rows, cols)
    id_to_key = G.id_to_key
    return {
        (id_to_key[row], id_to_key[col]): value
        for row, col, value in zip(rows.tolist(), cols.tolist(), values.tolist(), strict=True)
    }
