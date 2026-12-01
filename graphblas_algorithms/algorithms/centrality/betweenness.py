"""Brandes' betweenness centrality over a batch of sources at a time.

After LAGraph's LAGr_Betweenness (Kolodziej and Davis): row `i` of every matrix belongs to the
batch's `i`-th source, so each level of the walk is one matrix multiply for the whole batch.
"""

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, binary, monoid, unary
from graphblas.semiring import plus_first, plus_times

__all__ = ["betweenness_centrality", "edge_betweenness_centrality"]

# A batch holds up to `len(batch) * n` (source, node) pairs, at the walk's peak about 64 bytes a
# pair, so the default batch keeps a call near 256 MiB. The edge pass keeps each level's `W` and
# copies `sigma` and `W` into the product's operands, about twice that.
_BATCH_BUDGET = 256 * 1024**2
_BYTES_PER_PAIR = 64
_EDGE_BYTES_PER_PAIR = 128


def betweenness_centrality(G, sources=None, *, endpoints=False, chunksize=None):
    """Unnormalized, unweighted betweenness over the ordered pairs of sources and targets.

    For each node `v`, the sum over sources `s` and targets `t` of the fraction of shortest
    `s`-`t` paths that pass through `v`. `sources` is a list of node keys, or None for every
    node. `chunksize` is the number of sources per batch, None for a batch of about 256 MiB: a
    wider batch makes fewer, larger multiplies and holds more memory.
    """
    A, AT = _walk_matrices(G)
    result = Vector(float, A.nrows, name="betweenness_centrality")
    for batch in _batches(G, sources, chunksize, _BYTES_PER_PAIR):
        sigma, levels = _forward(A, batch)
        Q, _ = _backward(sigma, levels, AT)
        _add_dependencies(result, sigma, Q)
        if endpoints:
            # A reached node is the endpoint of the paths to it...
            reached = unary.one[float](sigma).new()
            result(binary.plus) << reached.reduce_columnwise(monoid.plus)
            # ...and each source of its paths to the others it reaches, `counts - 1`, less the
            # 1 it just got for reaching itself.
            counts = reached.reduce_rowwise(monoid.plus).new()
            result(binary.plus)[batch] << counts - 2
    return result


def edge_betweenness_centrality(G, sources=None, *, chunksize=None):
    """Unnormalized, unweighted edge betweenness over the ordered pairs of sources and targets.

    A Matrix with, at each edge `v -> w`, the sum over sources `s` and targets `t` of the
    fraction of shortest `s`-`t` paths that take the edge; a self-loop, or an edge on no
    shortest path, has no entry. An undirected graph's matrix is symmetric, each entry summing
    the paths that take the edge either way. `sources` and `chunksize` are as for
    `betweenness_centrality`, a batch holding about twice the memory.
    """
    A, AT = _walk_matrices(G)
    result = Matrix(float, A.nrows, A.ncols, name="edge_betweenness_centrality")
    for batch in _batches(G, sources, chunksize, _EDGE_BYTES_PER_PAIR):
        sigma, levels = _forward(A, batch)
        _, W = _backward(sigma, levels, AT, edges=True)
        _add_edge_credit(result, A, [_sources(batch, A.ncols), *levels[:-1]], W)
    if not G.is_directed():
        result << binary.plus(result | result.T)
    return result


def _walk_matrices(G):
    A = G.get_property("offdiag")
    # A self-loop in `AT` is harmless: each step back down keeps only the level above.
    AT = G.get_property("AT") if G.is_directed() else A
    return A, AT


def _batches(G, sources, chunksize, bytes_per_pair):
    n = len(G)
    ids = np.arange(n, dtype=np.uint64) if sources is None else G.list_to_ids(sources)
    if chunksize is None:
        chunksize = _BATCH_BUDGET // (bytes_per_pair * max(n, 1))
    size = max(1, chunksize)
    for start in range(0, len(ids), size):
        yield ids[start : start + size]


def _forward(A, batch):
    """The shortest-path counts from each source, all of them and per level below the sources."""
    # Floats, as NetworkX counts: on a 40 x 40 grid the counts pass 2**63.
    level = _sources(batch, A.ncols)
    sigma = level.dup(name="sigma")
    # Sparse while few pairs are reached, so memory follows the reach; a bitmap from a hundredth
    # of the batch on, so adding a level in and masking the next multiply cost the level, not sigma.
    sigma.ss.config["bitmap_switch"] = 0.01
    levels = []
    while True:
        level = plus_first[float](level @ A).new(mask=~sigma.S)
        if level.nvals == 0:
            return sigma, levels
        levels.append(level)
        sigma(binary.plus) << level


def _sources(batch, n):
    """1.0 at each source's own node, a row per source."""
    rows = np.arange(len(batch), dtype=np.uint64)
    return Matrix.from_coo(rows, batch, 1.0, float, nrows=len(batch), ncols=n)


def _backward(sigma, levels, AT, *, targets=None, edges=False):
    """`Q = delta / sigma` on every pair the batch reaches and, with `edges`, `W` by level.

    `delta[s, v]` is `sigma[s, v]` times the sum, over the successors `w` of `v` on the level
    below, of `(t(w) + delta[s, w]) / sigma[s, w]`, where `t(w)` is 1 if `w` is a target and 0
    if not; every node is a target when `targets`, a Vector, is None. So `Q = delta / sigma` is,
    at `v`, the sum over those `w` of `W[s, w] = t(w) / sigma[s, w] + Q[s, w]`: each level back
    up is one multiply. A node is on one level per source, so its `Q` is found once, from the
    level below. With `edges`, `W` is kept for every level, the first below the sources first.
    """
    # Zero on every reached pair, so `inverse | Q` covers a whole level and a sink's `delta` is
    # exactly 0.
    Q = binary.second(sigma, 0.0).new()
    inverse = unary.minv(sigma).new()
    if targets is not None:
        inverse << plus_first(inverse @ targets.diag())  # at the targets only
    W = []
    for d in range(len(levels) - 1, -1 if edges else 0, -1):
        if targets is None:
            # `inverse` has `Q`'s pattern, so the intersection is the union, and cheaper.
            Wd = binary.plus(inverse & Q).new(mask=levels[d].S)
        else:
            Wd = binary.plus(inverse | Q).new(mask=levels[d].S)
        if edges:
            W.append(Wd)
        if d > 0:
            Q(binary.plus) << plus_first[float](Wd @ AT).new(mask=levels[d - 1].S)
    W.reverse()
    return Q, W


def _add_dependencies(result, sigma, Q):
    """Add `delta = sigma * Q`, summed over the batch's sources, to each node."""
    Q(binary.times) << sigma
    result(binary.plus) << Q.reduce_columnwise(monoid.plus)


def _add_edge_credit(result, A, X, Y):
    """Add `X[d][s, v] * Y[d][s, w]`, summed over `d` and the sources `s`, at each edge `v -> w`.

    `X` and `Y` are lists of matrices, a row per source, paired by position; `X[d]` holds the
    level above `Y[d]`'s. Stacked a matrix to a block of rows, the row for `(d, s)` has entries
    in both only for nodes a level apart, so the product masked to the edges sums the terms of
    exactly the edges from one level to the next.
    """
    if not Y:
        return
    X = gb.ss.concat([[tile] for tile in X])
    Y = gb.ss.concat([[tile] for tile in Y])
    # A dot product per edge: the outer products would pair every node on a level with every
    # node on the next before the mask kept the few that are edges.
    result(binary.plus, mask=A.S, axb_method="dot") << plus_times(X.T @ Y)
