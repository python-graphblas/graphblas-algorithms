"""Brandes' betweenness centrality over a batch of sources at a time.

After LAGraph's LAGr_Betweenness (Kolodziej and Davis): row `i` of every matrix belongs to the
batch's `i`-th source, so each level of the walk is one matrix multiply for the whole batch.
"""

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, binary, monoid, unary
from graphblas.semiring import plus_first, plus_times

from .._bfs import _adjacency
from .._chunks import split_by_memory
from .._helpers import as_graph, axb_options, check_argument, check_real
from ..shortest_paths._lengths import equal_weight
from ._betweenness_weighted import _BAND, weighted_betweenness

__all__ = ["betweenness_centrality", "edge_betweenness_centrality"]

# A batch holds up to `len(batch) * n` (source, node) pairs, each about 64 bytes at the walk's
# peak. The edge pass keeps each level's `W` and copies `sigma` and `W` into the product's
# operands, about twice that.
_BYTES_PER_PAIR = 64
_EDGE_BYTES_PER_PAIR = 128
# By weight a pair also has its length, and about one edge on a shortest path to it.
_WEIGHTED_BYTES_PER_PAIR = 640


def betweenness_centrality(
    G,
    sources=None,
    targets=None,
    *,
    source_values=None,
    weighted=True,
    endpoints=False,
    chunksize="256 MiB",
):
    """Unnormalized betweenness over the ordered pairs of sources and targets.

    A Vector with, for each node `v`, the sum over sources `s` and targets `t` of the fraction of
    shortest `s`-`t` paths that pass through `v`, or with `endpoints` also start or end there. It is
    0.0 for a node on no such path. `sources` and `targets` are each a list of labels or a Vector,
    by default all nodes. A node listed twice counts twice.

    `source_values`, a Vector, is how much each path counts by its source, such as the number of
    people who set out from there, or the state of a node in percolation centrality. A source
    without a value counts 0, and costs no search.

    There is a search from each source or, if edges are counted, from each target if those are
    fewer. `chunksize` is how many of them to take at once, or about how much memory that may use,
    such as "1 GiB", or None for all: a wider batch makes fewer, larger multiplies.

    This is for small graphs, or for few `sources`, as it searches from each. A random sample of
    them gives an estimate, as below.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.

    By weight, no cycle may have weight 0, and an edge of weight inf or NaN is not used. Paths are
    equally long only if their sums, added in FP64 from the source on, are equal to the last bit. So
    scale decimal weights and round them to whole numbers, as in
    `G.with_matrix(gb.unary.round(G.matrix * 1000).new(int))`. Counting edges is often more than ten
    times as fast.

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

    Divide by 2 to count each pair once:

    >>> friends.vector_to_dict(ga.betweenness_centrality(friends) / 2)["cat"]
    6.0
    """
    G = as_graph(G)
    weighted = weighted and equal_weight(G) is None
    ids, starts, ends, turned = _searches(G, sources, targets, source_values, weighted=weighted)
    n = len(G)
    if weighted:
        batches = split_by_memory(ids, n, chunksize, _WEIGHTED_BYTES_PER_PAIR)
        return weighted_betweenness(G, batches, starts, ends, endpoints=endpoints)
    A, AT = _adjacency(G, transpose=turned), _adjacency(G, transpose=not turned)
    result = Vector.from_scalar(0.0, n, name="betweenness_centrality")
    for batch in split_by_memory(ids, n, chunksize, _BYTES_PER_PAIR):
        if (counted := _forward(A, batch, starts, ends)) is None:
            more = _by_bands(G, A, batch, chunksize, starts, ends, endpoints=endpoints)
            result(binary.plus) << more
            continue
        sigma, levels, scales = counted
        counts = _counts(sigma, batch, starts, ends)
        Q, _ = _backward(sigma, levels, scales, AT, counts)
        Q(binary.times) << sigma
        result(binary.plus) << Q.reduce_columnwise(monoid.plus)
        if endpoints:
            result(binary.plus) << counts.reduce_columnwise(monoid.plus)
            from_each = counts.reduce_rowwise(monoid.plus).new().to_dense(0)
            # NumPy 2.0 does not count unsigned integers
            from_each = np.bincount(batch.astype(np.int64), from_each, minlength=n)
            result(binary.plus) << Vector.from_dense(from_each)
        del counted, sigma, levels, counts, Q  # before the next batch takes as much
    return result


def edge_betweenness_centrality(
    G, sources=None, targets=None, *, source_values=None, weighted=True, chunksize="256 MiB"
):
    """Unnormalized edge betweenness over the ordered pairs of sources and targets.

    A Matrix with, at each edge `v -> w`, the sum over sources `s` and targets `t` of the
    fraction of shortest `s`-`t` paths that take the edge; a self-loop, or an edge on no
    shortest path, has no entry or 0.0. An undirected graph's matrix is symmetric, each entry
    summing the paths that take the edge either way. `sources`, `targets`, `source_values` and
    `chunksize` are as for `betweenness_centrality`, and so is an estimate from a sample; the share
    of all pairs is the result divided by `n * (n - 1)`.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.

    This is for small graphs, or for few `sources`, as it searches from each.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations. What
    `betweenness_centrality` says of weights holds here too.
    """
    G = as_graph(G)
    weighted = weighted and equal_weight(G) is None
    ids, starts, ends, turned = _searches(G, sources, targets, source_values, weighted=weighted)
    n = len(G)
    if weighted:
        batches = split_by_memory(ids, n, chunksize, _WEIGHTED_BYTES_PER_PAIR)
        result = weighted_betweenness(G, batches, starts, ends, edges=True)
    else:
        A, AT = _adjacency(G, transpose=turned), _adjacency(G, transpose=not turned)
        result = Matrix(float, n, n, name="edge_betweenness_centrality")
        for batch in split_by_memory(ids, n, chunksize, _EDGE_BYTES_PER_PAIR):
            if (counted := _forward(A, batch, starts, ends)) is None:
                result(binary.plus) << _by_bands(G, A, batch, chunksize, starts, ends, edges=True)
                continue
            sigma, levels, scales = counted
            counts = _counts(sigma, batch, starts, ends)
            _, W = _backward(sigma, levels, scales, AT, counts, edges=True)
            _add_edge_credit(result, A, [_sources(batch, n), *levels[:-1]], W)
        if turned and G.is_directed():
            result = result.T.new(name=result.name)
    if not G.is_directed():
        result << binary.plus(result | result.T)
    return result


def _listed(G, nodes):
    """The ids of `nodes`, and a full Vector of how often each is listed, None for once each."""
    n = len(G)
    if nodes is None:
        return np.arange(n, dtype=np.uint64), None
    ids = G.list_to_ids(nodes)
    # NumPy 2.0 does not count unsigned integers
    return ids, Vector.from_dense(np.bincount(ids.astype(np.int64), minlength=n).astype(float))


def _searches(G, sources, targets, source_values, *, weighted):
    """`(ids, starts, ends, turned)`: walk from `ids`.

    A path counts its value in `starts` where it starts times that in `ends` where it ends. These
    are full Vectors, or None for 1 everywhere. If there are fewer targets than sources, walk from
    those, against the edges: `turned` is True, and the paths are the same. Not by weight, where the
    order in which floats are added can decide which paths tie.
    """
    source_ids, at_source = _listed(G, sources)
    target_ids, at_target = _listed(G, targets)
    values = None
    if source_values is not None:
        check_argument(G, source_values, "source_values")
        check_real(source_values, "`source_values`")
        dense = source_values.to_dense(0, dtype=float)
        source_ids = source_ids[dense[source_ids] != 0]
        values = Vector.from_dense(dense)
        at_source = values if at_source is None else binary.times(at_source & values).new()
    if len(target_ids) < len(source_ids) and not weighted:
        return target_ids, None, at_source, True
    return source_ids, values, at_target, False


def _forward(A, batch, starts, ends):
    """`(sigma, levels, scales)`: the shortest-path counts from each source, all and by level.

    Where they get too large for a float, `scales` has a power of 2 for the level, by which it and
    all below it are multiplied. Returns None if the smallest count would then be too small to
    divide the values of `_searches` by it.
    """
    # Floats, as NetworkX counts: on a 40 x 40 grid the counts pass 2**63.
    level = _sources(batch, A.ncols)
    sigma = level.dup(name="sigma")
    # Sparse while few pairs are reached, so memory follows the reach; a bitmap from a hundredth
    # of the batch on, so adding a level in and masking the next multiply cost the level, not sigma.
    sigma.ss.config["bitmap_switch"] = 0.01
    levels, scales = [], {}
    bits = 0  # the largest count is at most 2**bits
    more_bits = np.log2(A.ncols)  # as a count is at most the sum of all on the level above
    while True:
        level = plus_first[float](level @ A).new(mask=~sigma.S)
        if level.nvals == 0:
            return sigma, levels, scales
        bits += more_bits
        if bits > _BAND:
            bits = np.log2(level.reduce_scalar(monoid.max).get())
            if bits > 0.9 * _BAND:  # with some room, so that not every level is multiplied
                scales[len(levels)] = scale = 2.0 ** np.floor(0.9 * _BAND - bits)
                level << binary.times(level, scale)
                bits = 0.9 * _BAND
                values = [unary.abs(v).new() for v in (starts, ends) if v is not None]
                largest = np.prod([v.reduce(monoid.max).get() for v in values])
                if level.reduce_scalar(monoid.min).get() < 2.0**-_BAND * max(1, largest):
                    return None
        levels.append(level)
        sigma(binary.plus) << level


def _by_bands(G, A, batch, chunksize, starts, ends, **kwargs):
    """The betweenness by weight, which counts any number of paths, with 1 for each edge of `A`."""
    batches = split_by_memory(batch, A.nrows, chunksize, _WEIGHTED_BYTES_PER_PAIR)
    G = G.with_matrix(unary.one[int](A))
    return weighted_betweenness(G, batches, starts, ends, **kwargs)


def _sources(batch, n):
    """1.0 at each source's own node, a row per source."""
    rows = np.arange(len(batch), dtype=np.uint64)
    return Matrix.from_coo(rows, batch, 1.0, float, nrows=len(batch), ncols=n)


def _counts(sigma, batch, starts, ends):
    """How much each pair of a source and a node that it reaches counts, but not with itself."""
    itself = _sources(batch, sigma.ncols)
    counts = unary.one[float](sigma).new(mask=~itself.S)
    if ends is not None:
        counts << plus_times(counts @ ends.diag())
    if starts is not None:
        counts << plus_times(starts[batch].new().diag() @ counts)
    return counts


def _backward(sigma, levels, scales, AT, counts, *, edges=False):
    """`Q = delta / sigma` on every pair the batch reaches and, with `edges`, `W` by level.

    `delta[s, v]` is `sigma[s, v]` times the sum, over the successors `w` of `v` on the level
    below, of `(counts[s, w] + delta[s, w]) / sigma[s, w]`. So `Q` is, at `v`, the sum over those
    `w` of `W[s, w] = counts[s, w] / sigma[s, w] + Q[s, w]`: each level back up is one multiply. A
    node is on one level per source, so its `Q` is found once, from the level below. With `edges`,
    `W` is kept for every level, the first below the sources first. A level in `scales` has its `W`
    multiplied by the same, to go with the counts of the level above.
    """
    # Zero on every reached pair, so a sink's `delta` is exactly 0.
    Q = binary.second(sigma, 0.0).new()
    share = binary.truediv(counts & sigma).new()
    W = []
    for d in range(len(levels) - 1, -1 if edges else 0, -1):
        Wd = binary.plus(share & Q).new(mask=levels[d].S)
        if d in scales:
            Wd << binary.times(Wd, scales[d])
        if edges:
            W.append(Wd)
        if d > 0:
            above = levels[d - 1].S
            Q(binary.plus) << plus_first[float](Wd @ AT).new(mask=above, **axb_options(above))
    W.reverse()
    return Q, W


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
