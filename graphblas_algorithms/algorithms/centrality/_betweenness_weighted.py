"""Betweenness along the shortest paths by weight, over a batch of sources at a time.

A pair is a node and a source, numbered `node * k + i` for the batch's `i`-th source of `k`. With
the lengths known, the edges on shortest paths join pairs into a graph without cycles, and both
passes of Brandes' algorithm take each of its edges once.
"""

import numpy as np
from graphblas import Matrix, Vector
from graphblas.semiring import plus_first, plus_pair

from ..shortest_paths.weighted import bellman_ford_path_lengths, without_nan_and_inf

_BLOCK = 2**20  # pairs of an edge and a source to compare at once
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
    for batch, edge, source in _shortest_path_edges(G, batches, tails, heads, weights):
        k = len(batch)
        tail, head = (ids[edge].astype(np.int64) * k + source for ids in (tails, heads))
        starts = batch.astype(np.int64) * k + np.arange(k)
        paths, levels, steps = _count_paths(starts, tail, head, n * k)
        reached = paths > 0
        # Per path to a pair: the share that ends there, and in `passed` the share that goes on.
        ends = np.zeros(n * k)
        ends[reached] = 1 / paths[reached]
        if targets is not None:
            ends = (ends.reshape(n, k) * targets).ravel()
        passed = np.zeros(n * k)
        steps_back = steps.T.new()
        for level in reversed(levels[1:]):
            share = Vector.from_coo(level, ends[level] + passed[level], size=n * k)
            pairs, values = plus_first[float](share @ steps_back).new().to_coo()
            passed[pairs] += values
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

    Yields `(batch, edge, source)`, a batch in halves if its paths have too many edges. An edge is
    on a shortest path if its tail's length and its weight add up to its head's length, exactly:
    lengths are such sums themselves, added in the same order.
    """
    for batch in batches:
        D = bellman_ford_path_lengths(G, G.list_to_keys(batch.tolist()))
        none = np.inf if D.dtype.np_type.kind == "f" else np.iinfo(np.int64).max
        lengths = np.ascontiguousarray(D.to_dense(fill_value=none).T)
        todo = [(batch, lengths)]
        while todo:
            batch, lengths = todo.pop()
            found = _tight(lengths, tails, heads, weights.astype(lengths.dtype), none)
            if found is not None:
                yield batch, *found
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


def _count_paths(starts, tail, head, size):
    """The shortest paths to each pair, the pairs by level, and the edges as a Matrix.

    A pair's level comes after those of all the pairs with an edge to it.
    """
    steps = Matrix.from_coo(tail, head, True, nrows=size, ncols=size)
    waiting = np.bincount(head, minlength=size)  # edges from pairs whose paths are not counted yet
    paths = np.zeros(size)
    paths[starts] = 1
    levels = []
    level = starts
    while len(level) > 0:
        levels.append(level)
        frontier = Vector.from_coo(level, paths[level], size=size)
        pairs, values = plus_first[float](frontier @ steps).new().to_coo()
        paths[pairs] += values
        waiting[pairs] -= plus_pair[int](frontier @ steps).new().to_coo()[1]
        level = pairs[waiting[pairs] == 0].astype(np.int64)
    if waiting.any():
        # No pair comes first on a cycle of weight 0, or of weights too small to change a sum.
        raise NotImplementedError(
            "shortest paths over a cycle of weight 0 cannot be counted: weights must be above 0, "
            "and an undirected edge of weight 0 is such a cycle"
        )
    return paths, levels, steps
