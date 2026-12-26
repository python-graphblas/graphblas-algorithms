"""Bridges, cut nodes and biconnected components, by the method of Tarjan and Vishkin (1985).

Number the nodes of a rooted forest in preorder, and a node's subtree is a run of numbers. So the
least and greatest number that a subtree reaches by edges off the forest say whether any of them
leaves it. Every step is a pass over arrays, and the passes grow with the logarithm of the depth.
"""

from collections import namedtuple

import numpy as np
from graphblas import Matrix
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

from graphblas_algorithms.classes._labels import vector_from_ids

from .._helpers import as_undirected_graph
from ._labels import spanning_walk

__all__ = [
    "articulation_points",
    "biconnected_component_edges",
    "biconnected_components",
    "bridges",
    "is_biconnected",
]

# Nodes are named by their place in a breadth-first walk of the whole graph from an extra node, 0,
# that is joined to the first node of each component. Arrays by place: `ids`, the node's id;
# `parent`; `pre`, its preorder number; `size`, of its subtree; `low` and `high`, the least and
# greatest preorder numbers in its subtree or an edge off the forest away from it. `tails` and
# `heads` are the ends of the edges off the forest, each edge both ways; `loops`, the nodes with a
# self-loop.
_Forest = namedtuple("_Forest", "ids parent pre size low high tails heads loops")


def _forest(G):
    G = as_undirected_graph(G)
    indptr, indices, _ = G._A.to_csr()
    n = len(G)
    ids, before = spanning_walk(indptr, indices)
    before[n] = n
    place = np.empty(n + 1, np.int64)
    place[ids] = np.arange(n + 1)
    parent = place[before[ids]]  # ascending, as the walk goes

    ancestors = []  # each node's 1st, 2nd, 4th, ... ancestor, until all are node 0
    above = parent
    while above.any():
        ancestors.append(above)
        above = above[above]

    def over_subtrees(ufunc, values):
        for above in ancestors:
            ufunc.at(values, above, values.copy())

    size = np.ones(n + 1, np.int64)
    over_subtrees(np.add, size)
    size[0] = 0  # it has no siblings
    # A node comes after its parent and the subtrees of the siblings before it.
    ahead = np.cumsum(size) - size
    pre = 1 + ahead - ahead[np.searchsorted(parent, parent)]
    pre[0] = 0
    for above in ancestors:
        pre += pre[above]

    tails = np.repeat(place[:n], np.diff(indptr.astype(np.int64)))
    heads = place[indices]
    loops = tails[tails == heads]
    off = (tails != heads) & (parent[tails] != heads) & (parent[heads] != tails)
    tails, heads = tails[off], heads[off]
    low, high = pre.copy(), pre.copy()
    np.minimum.at(low, tails, pre[heads])
    np.maximum.at(high, tails, pre[heads])
    over_subtrees(np.minimum, low)
    over_subtrees(np.maximum, high)
    return _Forest(ids, parent, pre, size, low, high, tails, heads, loops)


def bridges(G):
    """The edges of an undirected graph that lie on no cycle, as a boolean Matrix.

    Each edge is there in both directions. Removing a bridge disconnects its two ends. One-way edges
    can cut nodes off without a bridge: in a directed graph, two nodes have a way there and back
    only if they are in the same one of its `strongly_connected_components`.
    """
    f = _forest(G)
    n = len(G)
    stays = (f.low >= f.pre) & (f.high < f.pre + f.size)
    below = np.flatnonzero((f.parent > 0) & stays)
    us, vs = f.ids[f.parent[below]], f.ids[below]
    return Matrix.from_coo(np.r_[us, vs], np.r_[vs, us], True, nrows=n, ncols=n, name="bridges")


def _blocks(G):
    """The forest, the places of its nodes with a parent, and the component of each one's edge up.

    The components are numbered from 0, and nodes without a parent have no meaningful number.
    """
    f = _forest(G)
    n = len(f.ids)
    below = np.flatnonzero(f.parent > 0)
    # The edges above two nodes share a component when an edge off the forest joins the nodes,
    # since a breadth-first forest has no edge from a node to an ancestor other than its parent.
    # So do the edges above a node and its parent, when an edge leaves the parent's subtree from
    # the node's.
    inner = below[f.parent[f.parent[below]] > 0]
    up = f.parent[inner]
    leaves = (f.low[inner] < f.pre[up]) | (f.high[inner] >= f.pre[up] + f.size[up])
    rows = np.r_[f.tails, inner[leaves]]
    cols = np.r_[f.heads, up[leaves]]
    _, block = connected_components(csr_array((np.ones(len(rows)), (rows, cols)), (n, n)), False)
    used = np.zeros(n, bool)
    used[block[below]] = True
    return f, below, (np.cumsum(used) - 1)[block]


def articulation_points(G):
    """The nodes of an undirected graph whose removal disconnects others, as a boolean Vector."""
    f, below, block = _blocks(G)
    up = f.parent[below]
    # A node is one when its edges in the forest lie in two components. Where it has no edge up,
    # compare its edges down with any one of them.
    first = f.parent[up] == 0
    block[up[first]] = block[below[first]]
    cut = up[block[below] != block[up]]
    return vector_from_ids(f.ids[cut], size=len(G), name="articulation_points")


def biconnected_components(G):
    """The nodes of each biconnected component of an undirected graph, as a boolean Matrix.

    There is a row for each component and a column for each node. No single node's removal
    disconnects a component. Two of them share at most one node, an articulation point. A node
    without an edge to another is in none.
    """
    f, below, block = _blocks(G)
    name = "biconnected_components"
    rows = block[below]
    if len(rows) == 0:
        # Made of a scalar, as below, its columns would have sums in SuiteSparse:GraphBLAS 10.5
        return Matrix(bool, 0, len(G), name=name)
    return Matrix.from_coo(
        np.r_[rows, rows],
        np.r_[f.ids[below], f.ids[f.parent[below]]],
        True,
        nrows=rows.max() + 1,
        ncols=len(G),
        name=name,
    )


def biconnected_component_edges(G):
    """The biconnected component of each edge of an undirected graph, as a Matrix.

    Entry `[i, j]` is the row that the edge's component has in `biconnected_components(G)`. A
    self-loop counts with the edges that lead to the first node of its connected component; on
    that node itself, it has no entry.
    """
    f, below, block = _blocks(G)
    n = len(G)
    up = f.parent[below]
    loops = f.loops[f.parent[f.loops] > 0]
    # An edge off the forest is in the component of the edge above either of its ends.
    rows = np.r_[below, up, f.tails, loops]
    cols = np.r_[up, below, f.heads, loops]
    numbers = block[np.r_[below, below, f.tails, loops]]
    name = "biconnected_component_edges"
    return Matrix.from_coo(f.ids[rows], f.ids[cols], numbers, nrows=n, ncols=n, name=name)


def is_biconnected(G):
    """Whether an undirected graph has an edge, and no single node's removal disconnects it."""
    B = biconnected_components(G)
    return B.nrows == 1 and B.nvals == len(G)
