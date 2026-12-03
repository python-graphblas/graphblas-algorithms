import itertools

import numpy as np
from graphblas import Matrix, agg, replace
from graphblas.semiring import any_pair

from .._bfs import _adjacency, _bfs_level, _bfs_plain, _visited

__all__ = ["global_reaching_centrality", "local_reaching_centrality"]

# The most (source, node) slots one block of walks holds; its bitmap is this many bytes. A
# graph of up to 8192 nodes is walked in one block.
_BLOCK_SLOTS = 2**26


def _reaching(G, ids):
    """The local reaching centrality of each node of `ids`, by one walk from all of them at once.

    A breadth-first search from every source of the block, one product per level. On a
    directed graph a node's value is the share of the other nodes it reaches. On an undirected
    one it is the sum of `1 / d` over the nodes at length `d`, as a share of the other nodes:
    each level adds its count over its length, so the sum depends only on how many nodes each
    level holds.
    """
    A = _adjacency(G)
    n = A.nrows
    frontier = Matrix.from_coo(np.arange(len(ids)), ids, True, nrows=len(ids), ncols=n)
    seen = _visited(frontier.dup(name="seen"))
    sums = np.zeros(len(ids))
    any_pair_bool = any_pair[bool]
    for length in itertools.count(1):
        frontier(~seen.S, replace) << any_pair_bool(frontier @ A)
        if frontier.nvals == 0:
            break
        seen(frontier.S) << True
        if not G.is_directed():
            rows, counts = frontier.reduce_rowwise(agg.count).new().to_coo()
            sums[rows] += counts / length
    if G.is_directed():
        rows, counts = seen.reduce_rowwise(agg.count).new().to_coo()
        sums[rows] = counts - 1
    return sums / (n - 1)


def global_reaching_centrality(G):
    """The mean, over the nodes, of how far each falls short of the most any node reaches.

    NetworkX's local values in id order, which is node order for a converted graph, summed by
    Python's `sum` as NetworkX sums them.
    """
    n = len(G)
    size = max(1, _BLOCK_SLOTS // n)
    local = np.empty(n)
    for start in range(0, n, size):
        ids = np.arange(start, min(start + size, n), dtype=np.uint64)
        local[ids] = _reaching(G, ids)
    return sum((local.max() - local).tolist()) / (n - 1)


def local_reaching_centrality(G, v):
    """The share of the other nodes `v` reaches; undirected, each counts `1 / d` at length `d`.

    The undirected terms are NetworkX's, nearest first, summed by Python's `sum` as NetworkX
    sums them.
    """
    n = len(G)
    if G.is_directed():
        return (_bfs_plain(G, v).nvals - 1) / (n - 1)
    _, levels = _bfs_level(G, v).to_coo()
    per_level = np.bincount(levels)[1:]
    terms = np.repeat(1 / np.arange(1, len(per_level) + 1), per_level)
    return sum(terms.tolist()) / (n - 1)
