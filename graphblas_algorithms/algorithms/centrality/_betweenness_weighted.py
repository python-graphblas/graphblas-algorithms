"""Betweenness along the shortest paths by weight, over a batch of sources at a time.

A pair is a node and a source, numbered `node * k + i` for the batch's `i`-th source of `k`. With
the lengths known, the edges on shortest paths join pairs into a graph without cycles, and both
passes of Brandes' algorithm take each of its edges once.
"""

import numpy as np
import scipy as sp
from graphblas import Matrix, Vector
from graphblas.semiring import plus_first, plus_pair

from ..shortest_paths.weighted import bellman_ford_path_lengths, without_nan_and_inf

_BLOCK = 2**20  # pairs of an edge and a source to compare at once
_MOST_LEVELS = 64  # to take one at a time, before two triangular solves do the rest at once
_MOST_EDGES = 2**21  # on the shortest paths of a batch, at about 400 bytes each at the peak


def weighted_betweenness(G, batches, *, targets=None, endpoints=False, edges=False):
    """What the functions in `betweenness` and `betweenness_subset` return, by weight.

    A Vector, or with `edges` a Matrix that holds each edge in its own direction. `batches` are
    arrays of the ids of the sources. `targets` is a Vector with 1.0 at each target and 0.0
    elsewhere, None for every node.
    """
    G = without_nan_and_inf(G)  # such an edge leads nowhere
    A = G.get_property("offdiag")
    n = A.nrows
    tails, heads, weights = A.to_coo()
    if targets is not None:
        targets = targets.to_dense()[:, None]
    result = np.zeros(len(tails) if edges else n)
    for batch, lengths, edge, source in _shortest_path_edges(G, batches, tails, heads, weights):
        k = len(batch)
        tail, head = (ids[edge].astype(np.int64) * k + source for ids in (tails, heads))
        starts = batch.astype(np.int64) * k + np.arange(k)
        counted = _count_paths(starts, tail, head, lengths.ravel())
        if counted is None and weights.min() > 0:
            raise NotImplementedError(
                "shortest paths cannot be counted: a weight is so small beside the others that "
                "adding it does not change the length of a path"
            )
        if counted is None:
            raise NotImplementedError(
                "shortest paths over a cycle of weight 0 cannot be counted: weights must be above "
                "0, and an undirected edge of weight 0 is such a cycle"
            )
        paths, pass_back = counted
        reached = paths > 0
        # Per path to a pair: the share that ends there, and in `passed` the share that goes on.
        ends = np.zeros(n * k)
        ends[reached] = 1 / paths[reached]
        if targets is not None:
            ends = (ends.reshape(n, k) * targets).ravel()
        passed = pass_back(ends)
        if edges:
            credit = paths[tail] * (ends[head] + passed[head])
            result += np.bincount(edge, credit, minlength=len(tails))
            continue
        passed[starts] = 0  # a source is an end of its paths, not between
        result += (paths * passed).reshape(n, k).sum(axis=1)
        if endpoints:
            reached = reached.reshape(n, k)
            result += reached.sum(axis=1)
            # A source is an end of the path to each other node, but there is none to itself.
            np.add.at(result, batch, reached.sum(axis=0) - 2)
    if edges:
        return Matrix.from_coo(tails, heads, result, nrows=n, ncols=n)
    return Vector.from_dense(result)


def _shortest_path_edges(G, batches, tails, heads, weights):
    """Each edge on a shortest path from a source, as its position and the source's in the batch.

    Yields `(batch, lengths, edge, source)`, with a row of lengths for each node, and a batch in
    halves if its paths have too many edges. An edge is on a shortest path if its tail's length and
    its weight add up to its head's length, exactly: lengths are such sums themselves, added in the
    same order.
    """
    # FP32 weights are added in FP64, as in the functions that give the paths, so that ties are too
    dtype = float if weights.dtype.kind == "f" else None
    for batch in batches:
        D = bellman_ford_path_lengths(G, G.list_to_keys(batch.tolist()), dtype=dtype)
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


def _count_paths(starts, tail, head, lengths):
    """The shortest paths to each pair, and a function to go back over them.

    `pass_back(ends)` is, at each pair, the sum over its edges to other pairs of what is in `ends`
    there and of its own result there. Returns None if the edges have a cycle.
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

    def pass_back(ends):
        steps_back = steps.T.new()
        passed = np.zeros(size)
        for level in reversed(levels[1:]):
            share = Vector.from_coo(level, ends[level] + passed[level], size=size)
            pairs, values = plus_first[float](share @ steps_back).new().to_coo()
            passed[pairs] += values
        return passed

    return paths, pass_back


def _count_paths_by_solving(starts, tail, head, lengths):
    """`_count_paths` where each edge leads to a longer length, in a time without the levels.

    The paths to a pair are those to the pairs before it, `x = starts + steps.T @ x`. In order of
    length that is a triangular system, and so is the way back.
    """
    size = len(lengths)
    place = np.empty(size, np.int64)
    place[np.argsort(lengths)] = np.arange(size)
    # With the ones on the diagonal: SciPy 1.11 skips the entry in their place without a look
    values = np.r_[np.full(len(tail), -1.0), np.ones(size)]
    rows, cols = np.r_[place[tail], place], np.r_[place[head], place]
    A = sp.sparse.csr_array((values, (rows, cols)), shape=(size, size))
    del values, rows, cols

    def solve(A, b, lower):
        x = np.empty(size)
        x[place] = b
        solution = sp.sparse.linalg.spsolve_triangular(A, x, lower=lower, unit_diagonal=True)
        return solution[place]

    def pass_back(ends):
        return solve(A, np.bincount(tail, ends[head], minlength=size), False)

    return solve(A.T.tocsr(), np.bincount(starts, minlength=size), True), pass_back
