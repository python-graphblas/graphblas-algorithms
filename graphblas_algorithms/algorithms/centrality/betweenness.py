"""Brandes' betweenness centrality over a batch of sources at a time.

After LAGraph's LAGr_Betweenness (Kolodziej and Davis): row `i` of every matrix belongs to the
batch's `i`-th source, so each level of the walk is one matrix multiply for the whole batch.
"""

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, binary, monoid, unary
from graphblas.semiring import plus_first, plus_times

from graphblas_algorithms.utils import normalize_chunksize

from .._bfs import _adjacency
from .._helpers import as_graph, axb_options
from ..shortest_paths._hop_counts import equal_weight
from ._betweenness_weighted import weighted_betweenness

__all__ = ["betweenness_centrality", "edge_betweenness_centrality"]

# A batch holds up to `len(batch) * n` (source, node) pairs, each about 64 bytes at the walk's
# peak. The edge pass keeps each level's `W` and copies `sigma` and `W` into the product's
# operands, about twice that.
_BYTES_PER_PAIR = 64
_EDGE_BYTES_PER_PAIR = 128
# By weight a pair also has its length, and about one edge on a shortest path to it.
_WEIGHTED_BYTES_PER_PAIR = 640


def betweenness_centrality(G, sources=None, *, weighted=True, endpoints=False, chunksize="256 MiB"):
    """Unnormalized betweenness over the ordered pairs of sources and targets.

    For each node `v`, the sum over sources `s` and targets `t` of the fraction of shortest `s`-`t`
    paths that pass through `v`. `sources` is a list of labels or a Vector, by default all nodes.
    `chunksize` bounds a batch by its number of sources or by its memory, None for every source at
    once: a wider batch makes fewer, larger multiplies.

    This is for small graphs, or for few `sources`, as it searches from each. A random sample of
    them gives an estimate, as below.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.

    By weight, no cycle may have weight 0, and an edge of weight inf or NaN is not used. Paths are
    equally long only if their sums, added in FP64 from the source on, are equal to the last bit.
    Counting edges is often more than ten times as fast.

    For an estimate in `k / n` of the time, give a random sample of `k` of the `n` nodes, such as
    `sources=random.sample(list(G), k)`, and multiply the result by `n / k`. It is right on
    average, and four times the `k` halves the error. Divide by `(n - 1) * (n - 2)`, for either kind
    of graph, for the share of all pairs that NetworkX gives by default, or by `n * (n - 1)` with
    `endpoints`.

    Examples
    --------
    A high value means that many others are joined through this node. Here Cat and Dan link two
    groups of friends. Six pairs have their shortest path through Cat, and each pair counts twice,
    once from either end:

    >>> import graphblas_algorithms as ga
    >>> one = ["ann", "ann", "bob", "cat", "dan", "dan", "eve"]
    >>> other = ["bob", "cat", "cat", "dan", "eve", "fay", "fay"]
    >>> friends = ga.Graph.from_edges(one, other)
    >>> friends.vector_to_dict(ga.betweenness_centrality(friends))
    {'ann': 0.0, 'bob': 0.0, 'cat': 12.0, 'dan': 12.0, 'eve': 0.0, 'fay': 0.0}
    """
    G = as_graph(G)
    if weighted and equal_weight(G) is None:
        batches = _batches(G, sources, chunksize, _WEIGHTED_BYTES_PER_PAIR)
        return weighted_betweenness(G, batches, endpoints=endpoints)
    A, AT = _adjacency(G), _adjacency(G, transpose=True)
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


def edge_betweenness_centrality(G, sources=None, *, weighted=True, chunksize="256 MiB"):
    """Unnormalized edge betweenness over the ordered pairs of sources and targets.

    A Matrix with, at each edge `v -> w`, the sum over sources `s` and targets `t` of the
    fraction of shortest `s`-`t` paths that take the edge; a self-loop, or an edge on no
    shortest path, has no entry or 0.0. An undirected graph's matrix is symmetric, each entry
    summing the paths that take the edge either way. `sources` and `chunksize` are as for
    `betweenness_centrality`, and so is an estimate from a sample; the share of all pairs is the
    result divided by `n * (n - 1)`.

    This is for small graphs, or for few `sources`, as it searches from each.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations. What
    `betweenness_centrality` says of weights holds here too.
    """
    G = as_graph(G)
    if weighted and equal_weight(G) is None:
        batches = _batches(G, sources, chunksize, _WEIGHTED_BYTES_PER_PAIR)
        result = weighted_betweenness(G, batches, edges=True)
    else:
        A, AT = _adjacency(G), _adjacency(G, transpose=True)
        result = Matrix(float, A.nrows, A.ncols, name="edge_betweenness_centrality")
        for batch in _batches(G, sources, chunksize, _EDGE_BYTES_PER_PAIR):
            sigma, levels = _forward(A, batch)
            _, W = _backward(sigma, levels, AT, edges=True)
            _add_edge_credit(result, A, [_sources(batch, A.ncols), *levels[:-1]], W)
    if not G.is_directed():
        result << binary.plus(result | result.T)
    return result


def _batches(G, sources, chunksize, bytes_per_pair):
    n = len(G)
    ids = np.arange(n, dtype=np.uint64) if sources is None else G.list_to_ids(sources)
    size = normalize_chunksize(chunksize, bytes_per_pair * n, n) or max(len(ids), 1)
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
    below, of `(t(w) + delta[s, w]) / sigma[s, w]`. `t(w)` counts the paths that end at `w`:
    its value in `targets`, a full Vector, or 1 for every node if that is None. So `Q` is, at
    `v`, the sum over those `w` of `W[s, w] = t(w) / sigma[s, w] + Q[s, w]`: each level back up
    is one multiply. A node is on one level per source, so its `Q` is found once, from the level
    below. With `edges`, `W` is kept for every level, the first below the sources first.
    """
    # Zero on every reached pair, so a sink's `delta` is exactly 0.
    Q = binary.second(sigma, 0.0).new()
    ends = unary.minv(sigma).new()
    if targets is not None:
        ends << plus_times(ends @ targets.diag())
    W = []
    for d in range(len(levels) - 1, -1 if edges else 0, -1):
        Wd = binary.plus(ends & Q).new(mask=levels[d].S)
        if edges:
            W.append(Wd)
        if d > 0:
            above = levels[d - 1].S
            Q(binary.plus) << plus_first[float](Wd @ AT).new(mask=above, **axb_options(above))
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
