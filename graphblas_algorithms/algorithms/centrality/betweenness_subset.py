"""Betweenness restricted to paths from some sources to some targets, on the batched walk."""

from graphblas import Matrix, Vector, binary, unary
from graphblas.semiring import plus_first, plus_pair

from .betweenness import (
    _BYTES_PER_PAIR,
    _add_dependencies,
    _add_edge_credit,
    _backward,
    _batches,
    _forward,
    _sources,
    _walk_matrices,
)

__all__ = ["betweenness_centrality_subset", "edge_betweenness_centrality_subset"]

# The edge form keeps two terms a level and stacks `sigma` twice, as values and as ones.
_EDGE_SUBSET_BYTES_PER_PAIR = 160


def betweenness_centrality_subset(G, sources, targets, *, chunksize=None):
    """Unnormalized, unweighted betweenness over the paths from `sources` to `targets`.

    For each node `v`, the sum over sources `s` and targets `t` of the fraction of shortest
    `s`-`t` paths that pass through `v`. `sources` is a list of node keys, a source listed
    twice counting twice; `targets` is a collection of node keys, keys `G` does not have
    ignored. `chunksize` is as for `betweenness_centrality`.
    """
    A, AT = _walk_matrices(G)
    targets = G.set_to_vector(targets, ignore_extra=True)
    result = Vector(float, A.nrows, name="betweenness_centrality_subset")
    for batch in _batches(G, sources, chunksize, _BYTES_PER_PAIR):
        sigma, levels = _forward(A, batch)
        Q, _ = _backward(sigma, levels, AT, targets=targets)
        _add_dependencies(result, sigma, Q)
    return result


def edge_betweenness_centrality_subset(G, sources, targets, *, chunksize=None):
    """Unnormalized, unweighted edge betweenness over the paths from `sources` to `targets`.

    As NetworkX computes it: a node that is not a target passes its dependency back to the
    edges from its predecessors in equal shares, where the fraction of shortest paths would
    share it in proportion to their path counts, so the two differ where such a node's
    predecessors have unequal counts. A Matrix as `edge_betweenness_centrality` returns, an
    edge no counted path takes having no entry or 0.0; `sources` and `targets` are as for
    `betweenness_centrality_subset`.
    """
    A, AT = _walk_matrices(G)
    targets = G.set_to_vector(targets, ignore_extra=True)
    others = Vector(bool, A.nrows)
    others(~targets.S) << True
    result = Matrix(float, A.nrows, A.ncols, name="edge_betweenness_centrality_subset")
    for batch in _batches(G, sources, chunksize, _EDGE_SUBSET_BYTES_PER_PAIR):
        sigma, levels = _forward(A, batch)
        above = [_sources(batch, A.ncols), *levels[:-1]]
        T, N = _subset_edge_backward(sigma, levels, above, A, AT, targets, others)
        ones = [unary.one(level).new() for level in above]
        _add_edge_credit(result, A, above + ones, T + N)
    if not G.is_directed():
        result << binary.plus(result | result.T)
    return result


def _subset_edge_backward(sigma, levels, above, A, AT, targets, others):
    """By level, `T` and `N`: an edge `v -> w` gets `sigma[s, v] * T[s, w] + N[s, w]`.

    At a target `w`, `T` is `(1 + delta[s, w]) / sigma[s, w]`; at any other node, `N` is
    `delta[s, w]` over the number of its predecessors. `delta[s, v]` sums what the edges from
    `v` get. `above` is `sigma` on the level above each level, the sources' first.
    """
    sigma_t = plus_first(sigma @ targets.diag()).new()
    at_others = plus_first(sigma @ others.diag()).new().S
    delta = binary.second(sigma, 0.0).new()
    Ts, Ns = [], []
    for d in range(len(levels) - 1, -1, -1):
        level = levels[d].S
        T = binary.truediv(binary.plus(delta, 1.0).new(mask=level) & sigma_t).new()
        predecessors = plus_pair[float](above[d] @ A).new(mask=level)
        N = binary.truediv(delta & predecessors).new(mask=at_others)
        Ts.append(T)
        Ns.append(N)
        if d > 0:
            up = levels[d - 1].S
            delta(binary.plus) << binary.times(plus_first[float](T @ AT).new(mask=up) & sigma)
            delta(binary.plus) << plus_first[float](N @ AT).new(mask=up)
    Ts.reverse()
    Ns.reverse()
    return Ts, Ns
