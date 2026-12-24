"""Betweenness along the shortest paths by weight, over a batch of sources at a time.

A pair is a node and a source, numbered `node * k + i` for the batch's `i`-th source of `k`. With
the lengths known, the edges on shortest paths join pairs into a graph without cycles, and both
passes of Brandes' algorithm take each of its edges once.
"""

import numpy as np
import scipy as sp
from graphblas import Matrix, Vector
from graphblas.semiring import plus_first, plus_pair

from ..shortest_paths._lengths import without_nan_and_inf
from ..shortest_paths.weighted import bellman_ford_path_lengths

_BLOCK = 2**20  # pairs of an edge and a source to compare at once
_MOST_LEVELS = 64  # to take one at a time, before two triangular solves do the rest at once
_MOST_EDGES = 2**21  # on the shortest paths of a batch, at about 400 bytes each at the peak
_BAND = 900  # bits of a count that a float is to hold, for the count and its inverse to fit


def weighted_betweenness(G, batches, starts, ends, *, endpoints=False, edges=False):
    """What the functions in `betweenness` return, by weight.

    A Vector, or with `edges` a Matrix that holds each edge in its own direction. `batches` are
    arrays of the ids of the sources. A path counts its value in `starts` where it starts times that
    in `ends` where it ends: full Vectors, or None for 1 everywhere.
    """
    G = without_nan_and_inf(G)  # such an edge leads nowhere
    A = G.get_property("offdiag")
    n = A.nrows
    tails, heads, weights = A.to_coo()
    starts, ends = (np.ones(n) if x is None else x.to_dense() for x in (starts, ends))
    result = np.zeros(len(tails) if edges else n)
    for batch, lengths, edge, source in _shortest_path_edges(G, batches, tails, heads, weights):
        k = len(batch)
        tail, head = (ids[edge].astype(np.int64) * k + source for ids in (tails, heads))
        itself = batch.astype(np.int64) * k + np.arange(k)
        counted = _count_paths(itself, tail, head, lengths.ravel())
        if counted is None and weights.min() > 0:
            raise NotImplementedError(
                "shortest paths cannot be counted: a weight is so small beside the others that "
                "adding it does not change the length of a path. `weighted=False` counts edges"
            )
        if counted is None:
            raise NotImplementedError(
                "shortest paths over a cycle of weight 0 cannot be counted: weights must be above "
                "0, and an undirected edge of weight 0 is such a cycle. "
                "`weighted=False` counts edges"
            )
        paths, step, pass_back = counted
        counts = np.where(paths > 0, np.outer(ends, starts[batch]).ravel(), 0)
        counts[itself] = 0  # no path leads from a source to itself
        # Per path to a pair: the share that ends there, and in `passed` the share that goes on.
        share = np.divide(counts, paths, out=np.zeros(n * k), where=paths > 0)
        passed = pass_back(share)
        if edges:
            credit = paths[tail] * step * (share[head] + passed[head])
            result += np.bincount(edge, credit, minlength=len(tails))
            continue
        passed[itself] = 0  # a source is an end of its paths, not between
        result += (paths * passed).reshape(n, k).sum(axis=1)
        if endpoints:
            counts = counts.reshape(n, k)
            result += counts.sum(axis=1)
            np.add.at(result, batch, counts.sum(axis=0))
    if edges:
        name = "edge_betweenness_centrality"
        return Matrix.from_coo(tails, heads, result, nrows=n, ncols=n, name=name)
    return Vector.from_dense(result, name="betweenness_centrality")


def _shortest_path_edges(G, batches, tails, heads, weights):
    """Each edge on a shortest path from a source, as its position and the source's in the batch.

    Yields `(batch, lengths, edge, source)`, with a row of lengths for each node, and a batch in
    halves if its paths have too many edges. An edge is on a shortest path if its tail's length and
    its weight add up to its head's length, exactly: lengths are such sums themselves, added in the
    same order.
    """
    for batch in batches:
        D = bellman_ford_path_lengths(G, batch)
        none = np.inf if D.dtype.np_type.kind == "f" else np.iinfo(np.int64).max
        lengths = np.ascontiguousarray(D.to_dense(fill_value=none).T)
        todo = [(batch, lengths)]
        while todo:
            batch, lengths = todo.pop()
            found = _tight(lengths, tails, heads, weights.astype(lengths.dtype), none)
            if found is not None:
                yield batch, lengths, *found
            else:
                half = len(batch) // 2
                todo += [(batch[:half], lengths[:, :half]), (batch[half:], lengths[:, half:])]


def _tight(lengths, tails, heads, weights, none):
    """The edges and sources of `_shortest_path_edges`, or None if there are too many."""
    k = lengths.shape[1]
    size = max(1, _BLOCK // k)
    edges, sources, total = [], [], 0
    for start in range(0, max(len(tails), 1), size):
        part = slice(start, start + size)
        before = lengths[tails[part]]
        reached = before != none
        after = np.add(before, weights[part, None], out=before, where=reached)
        edge, source = np.nonzero(reached & (after == lengths[heads[part]]))
        edges.append(edge + start)
        sources.append(source)
        total += len(edge)
        if total > _MOST_EDGES and k > 1:
            return None
    return np.concatenate(edges), np.concatenate(sources)


@np.errstate(over="ignore")  # what does not fit is counted once more, in bands
def _count_paths(starts, tail, head, lengths):
    """`(paths, step, pass_back)`: the shortest paths to each pair, and what goes back over them.

    `pass_back(ends)` is, at each pair, the sum over its edges to other pairs of what is in `ends`
    there and of its own result there, times `step`. That is 1 for each edge, unless there are too
    many paths for a float: see `_count_paths_by_solving`. Returns None if the edges have a cycle.
    """
    size = len(lengths)
    steps = Matrix.from_coo(tail, head, True, nrows=size, ncols=size)
    waiting = np.bincount(head, minlength=size)  # edges from pairs whose paths are not counted yet
    paths = np.zeros(size)
    paths[starts] = 1
    levels = []
    level = starts
    while len(level) > 0:
        if len(levels) == _MOST_LEVELS and (lengths[tail] < lengths[head]).all():
            del steps, waiting, paths, levels  # for their memory
            return _count_paths_by_solving(starts, tail, head, lengths)
        levels.append(level)
        frontier = Vector.from_coo(level, paths[level], size=size)
        pairs, values = plus_first[float](frontier @ steps).new().to_coo()
        paths[pairs] += values
        waiting[pairs] -= plus_pair[int](frontier @ steps).new().to_coo()[1]
        # A level comes after those of all the pairs with an edge to it
        level = pairs[waiting[pairs] == 0].astype(np.int64)
    if waiting.any():
        return None
    if paths.max() >= 2.0**_BAND:
        order = np.zeros(size)
        for i, level in enumerate(levels):
            order[level] = i
        return _count_paths_by_solving(starts, tail, head, order)

    def pass_back(ends):
        steps_back = steps.T.new()
        passed = np.zeros(size)
        for level in reversed(levels[1:]):
            share = Vector.from_coo(level, ends[level] + passed[level], size=size)
            pairs, values = plus_first[float](share @ steps_back).new().to_coo()
            passed[pairs] += values
        return passed

    return paths, 1.0, pass_back


@np.errstate(over="ignore", invalid="ignore")
def _count_paths_by_solving(starts, tail, head, order):
    """`_count_paths` where each edge leads to a greater number in `order`, without the levels.

    The paths to a pair are those to the pairs before it, `x = starts + steps.T @ x`. In that order
    this is a triangular system, and so is the way back.

    A pair with `2**_BAND` paths or more is in a higher band: `paths` holds its number divided by
    `2**_BAND` once for each band. An edge to a higher band divides by as much, its `step`. There
    are never fewer paths to its head than to its tail, so none leads to a lower band.
    """
    size = len(order)
    place = np.empty(size, np.int64)
    place[np.argsort(order)] = np.arange(size)

    def system():
        # With the ones on the diagonal: SciPy 1.13 skips the entry in their place without a look
        values = np.r_[-step, np.ones(size)]
        rows, cols = np.r_[place[tail], place], np.r_[place[head], place]
        return sp.sparse.csr_array((values, (rows, cols)), shape=(size, size))

    def solve(A, b, lower):
        x = np.empty(size)
        x[place] = b
        solution = sp.sparse.linalg.spsolve_triangular(A, x, lower=lower, unit_diagonal=True)
        return solution[place]

    def pass_back(ends):
        return solve(A, np.bincount(tail, step * ends[head], minlength=size), False)

    band, step = np.zeros(size, np.int64), np.ones(len(tail))
    while True:
        A = system()
        paths = solve(A.T.tocsr(), np.bincount(starts, minlength=size), True)
        too_many = ~(paths < 2.0**_BAND)  # also inf, and the NaN that SuperLU makes of it
        if not too_many.any():
            return paths, step, pass_back
        band += too_many
        step = np.ldexp(1.0, _BAND * (band[tail] - band[head]))
