"""Trees of shortest paths, each an array of parents by id: the node before each node.

A root is its own parent, and a node that is in no tree has a negative one.
"""

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import breadth_first_order

from ._lengths import add_weights


def find_parents(edges, lengths, reached, sources):
    """The parents on shortest paths from `sources`, given the length to each node.

    `edges` is the tails, heads and weights of all but the self-loops, and `reached` says which
    nodes have a length.
    """
    tails, heads, weights = edges
    before, after = lengths[tails], lengths[heads]
    is_tight = reached[tails] & (add_weights(before, weights) == after)
    # Any edge on a shortest path will do if it comes from a strictly nearer node
    is_nearer = is_tight & (before < after)
    # With negative weights, the shortest path to a source may come from another one
    roots = sources[lengths[sources] == 0]
    n = len(lengths)
    parents = np.full(n, -1)
    parents[heads[is_nearer]] = tails[is_nearer]
    parents[roots] = roots
    if (parents[reached] < 0).any():
        # Weights of zero or less: search from the roots so that the parents make no cycle
        parents[:] = -1
        parents[roots] = roots
        # SciPy searches from one node, so give it one more, with an edge to each root. The ids may
        # be uint64, which NumPy would make float64 beside int64.
        rows = np.append(tails[is_tight].astype(np.int64), np.full(len(roots), n))
        cols = np.append(heads[is_tight].astype(np.int64), roots.astype(np.int64))
        graph = csr_array((np.ones(len(rows)), (rows, cols)), shape=(n + 1, n + 1))
        _add_reached(parents, graph, n)
        while (parents[reached] < 0).any():
            # Rounding round a cycle of weight 0 left no such edge to these nodes, or put a source
            # less than 0 from itself. Of the edges to them, and of the paths of no edges that
            # begin at a source, take the one that comes closest.
            left = sources[parents[sources] < 0]
            some = np.flatnonzero((parents[tails] >= 0) & (parents[heads] < 0))
            excess = add_weights(lengths[tails[some]], weights[some]) - lengths[heads[some]]
            excess = np.concatenate([-lengths[left], excess])
            best = np.argmin(excess)
            if best < len(left):
                node = left[best]
                parents[node] = node
            else:
                edge = some[best - len(left)]
                node = heads[edge]
                parents[node] = tails[edge]
            _add_reached(parents, graph, node)
    return parents


def _add_reached(parents, graph, start):
    """Add to the trees the nodes that are not in one and that a search from `start` reaches."""
    before = breadth_first_order(graph, start)[1][: len(parents)]
    is_new = (before >= 0) & (parents < 0)
    parents[is_new] = before[is_new]


def in_tree_order(parents):
    """The ids of the nodes in the trees, the roots first and each node after its parent."""
    ids = np.arange(len(parents))
    ancestor = np.where(parents < 0, ids, parents)
    depth = (ancestor != ids).astype(np.int64)  # of a node below `ancestor`
    while (above := depth[ancestor]).any():
        depth += above
        ancestor = ancestor[ancestor]
    ids = np.flatnonzero(parents >= 0)
    return ids[np.argsort(depth[ids], kind="stable")]
