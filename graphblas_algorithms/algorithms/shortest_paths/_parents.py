"""Trees of shortest paths, each an array of parents by id: the node before each node.

A root is its own parent, and a node that is in no tree has a negative one.
"""

import numpy as np


def find_parents(edges, lengths, reached, sources, *, is_counted=False):
    """The parents on shortest paths from `sources`, given the length to each node.

    `edges` is the tails, heads and weights of all but the self-loops, and `reached` says which
    nodes have a length. With `is_counted` the lengths are numbers of edges times one positive
    weight, not sums, so adding an edge may miss by rounding. An edge to a farther node is then
    always on a shortest path.
    """
    tails, heads, weights = edges
    # Any edge on a shortest path will do if it comes from a strictly nearer node
    is_tight = reached[tails]
    is_nearer = is_tight & (lengths[tails] < lengths[heads])
    if not is_counted:
        is_tight &= lengths[tails] + weights == lengths[heads]
        is_nearer &= is_tight
    # With negative weights, the shortest path to a source may come from another one
    roots = sources[lengths[sources] == 0]
    parents = np.full(len(lengths), -1)
    parents[heads[is_nearer]] = tails[is_nearer]
    parents[roots] = roots
    if (parents[reached] < 0).any():
        # Weights of zero or less: walk from the roots so that the parents make no cycle
        parents[:] = -1
        parents[roots] = roots
        _walk(parents, tails[is_tight], heads[is_tight])
        while (parents[reached] < 0).any():
            # Rounding round a cycle of weight 0 left no such edge to these nodes, or put a source
            # less than 0 from itself. Of the edges to them, and of the paths of no edges that
            # begin at a source, take the one that comes closest.
            left = sources[parents[sources] < 0]
            some = np.flatnonzero((parents[tails] >= 0) & (parents[heads] < 0))
            excess = lengths[tails[some]] + weights[some] - lengths[heads[some]]
            excess = np.concatenate([-lengths[left], excess])
            excess[np.isnan(excess)] = np.inf  # inf after -inf: any such edge will do
            best = np.argmin(excess)
            if best < len(left):
                parents[left[best]] = left[best]
            else:
                edge = some[best - len(left)]
                parents[heads[edge]] = tails[edge]
            _walk(parents, tails[is_tight], heads[is_tight])
    return parents


def _walk(parents, tails, heads):
    """Add to the trees what a breadth-first walk of these edges reaches from them."""
    while True:
        is_new = (parents[tails] >= 0) & (parents[heads] < 0)
        if not is_new.any():
            return
        parents[heads[is_new]] = tails[is_new]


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
