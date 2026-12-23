"""Betweenness restricted to paths from some sources to some targets, on the batched walk."""

from graphblas import Matrix, Vector, binary

from ...classes._utils import check_many
from .._bfs import _adjacency
from .._helpers import as_graph
from ..shortest_paths._hop_counts import equal_weight
from ._betweenness_weighted import weighted_betweenness
from .betweenness import (
    _BYTES_PER_PAIR,
    _EDGE_BYTES_PER_PAIR,
    _WEIGHTED_BYTES_PER_PAIR,
    _add_dependencies,
    _add_edge_credit,
    _backward,
    _batches,
    _forward,
    _sources,
)

__all__ = ["betweenness_centrality_subset", "edge_betweenness_centrality_subset"]


def betweenness_centrality_subset(G, sources, targets, *, weighted=True, chunksize="256 MiB"):
    """Unnormalized betweenness over the paths from `sources` to `targets`.

    For each node `v`, the sum over sources `s` and targets `t` of the fraction of shortest `s`-`t`
    paths that pass through `v`. `sources` and `targets` are each a list of labels or a Vector. A
    source listed twice counts twice, and a target that `G` does not have is ignored. `chunksize` is
    as for `betweenness_centrality`, and so is what it says of weights.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G)
    targets = _indicator(G, targets)
    if weighted and equal_weight(G) is None:
        batches = _batches(G, sources, chunksize, _WEIGHTED_BYTES_PER_PAIR)
        return weighted_betweenness(G, batches, targets=targets)
    A, AT = _adjacency(G), _adjacency(G, transpose=True)
    result = Vector(float, A.nrows, name="betweenness_centrality_subset")
    for batch in _batches(G, sources, chunksize, _BYTES_PER_PAIR):
        sigma, levels = _forward(A, batch)
        Q, _ = _backward(sigma, levels, AT, targets=targets)
        _add_dependencies(result, sigma, Q)
    return result


def edge_betweenness_centrality_subset(G, sources, targets, *, weighted=True, chunksize="256 MiB"):
    """Unnormalized edge betweenness over the paths from `sources` to `targets`.

    A Matrix as `edge_betweenness_centrality` returns, an edge no counted path takes having no
    entry or 0.0; the arguments are as for `betweenness_centrality_subset`.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G)
    targets = _indicator(G, targets)
    if weighted and equal_weight(G) is None:
        batches = _batches(G, sources, chunksize, _WEIGHTED_BYTES_PER_PAIR)
        result = weighted_betweenness(G, batches, targets=targets, edges=True)
    else:
        A, AT = _adjacency(G), _adjacency(G, transpose=True)
        result = Matrix(float, A.nrows, A.ncols, name="edge_betweenness_centrality_subset")
        for batch in _batches(G, sources, chunksize, _EDGE_BYTES_PER_PAIR):
            sigma, levels = _forward(A, batch)
            _, W = _backward(sigma, levels, AT, targets=targets, edges=True)
            _add_edge_credit(result, A, [_sources(batch, A.ncols), *levels[:-1]], W)
    if not G.is_directed():
        result << binary.plus(result | result.T)
    return result


def _indicator(G, nodes):
    """1.0 at each of `nodes` that `G` has, 0.0 elsewhere."""
    check_many(G._key_to_id, nodes)
    result = Vector(float, len(G))
    result << 0.0
    result(G.set_to_vector(nodes, ignore_extra=True).S) << 1.0
    return result
