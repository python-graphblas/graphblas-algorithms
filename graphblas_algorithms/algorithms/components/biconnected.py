"""Blocks (biconnected components) and cut nodes by Tarjan and Vishkin's method.

With a spanning forest numbered in preorder, as `bridges` numbers it, the blocks are the
connected components of a graph on the forest's edges, each named by its lower end, that joins
1. the edges above `a` and `b`, for each edge `a`-`b` off the forest whose ends are not one the
   other's ancestor; and
2. the edges above `v` and above its child `w`, when `w`'s subtree reaches a node outside `v`'s
   by an edge other than its own forest edges (`v` not a tree's root).
An edge off the forest lies in the block of the forest edge above its end later in preorder, and
a node is a cut node iff its forest edges lie in two blocks or more. Every step is a numpy pass,
and how many there are grows with log n, as for `bridges`.
"""

import numpy as np
from graphblas import Matrix

__all__ = ["articulation_ids", "block_edge_ids", "block_node_ids", "is_biconnected"]


def _forest(G):
    # `bridges` imports this package, so its forest is imported when first needed.
    from ..bridges import _entries_by_row, _forest_numbers

    return _forest_numbers(len(G), *_entries_by_row(G.get_property("offdiag")))


def _blocks(G, f=None):
    """`(f, block, later)`: the forest's numbers, and blocks named by node.

    `block[w]` is the block of the forest edge above `w`, and an edge off the forest lies in the
    block of the forest edge above its end `later`.
    """
    from ..bridges import _spanning_forest

    if f is None:
        f = _forest(G)
    pre, size, parent, children = f.pre, f.size, f.parent, f.children
    v = parent[children]
    inner = parent[v] >= 0
    w2 = children[inner]
    v2 = v[inner]
    out = (f.least[inner] < pre[v2]) | (f.greatest[inner] >= pre[v2] + size[v2])
    a, b = f.off_u, f.off_v
    a_later = pre[a] > pre[b]
    later = np.where(a_later, a, b)
    earlier = np.where(a_later, b, a)
    unrelated = pre[earlier] + size[earlier] <= pre[later]
    _, block = _spanning_forest(
        len(parent),
        np.concatenate([w2[out], earlier[unrelated]]),
        np.concatenate([v2[out], later[unrelated]]),
    )
    return f, block, later


def articulation_ids(G):
    """The cut nodes' ids, in id order."""
    f, block, _ = _blocks(G)
    children = f.children
    p = f.parent[children]
    nonroot = f.parent[p] >= 0
    cut = np.zeros(len(f.parent), bool)
    cut[p[nonroot & (block[children] != block[p])]] = True
    # A root is a cut node when its children's edges lie in two blocks or more: when one of
    # them is not in the block of the child written last.
    roots = p[~nonroot]
    child_blocks = block[children[~nonroot]]
    some = np.empty(len(cut), block.dtype)
    some[roots] = child_blocks
    cut[roots[child_blocks != some[roots]]] = True
    return np.flatnonzero(cut)


def _grouped(rows, cols, nrows, ncols):
    """`cols` grouped by `rows`, each group once and in order, and where each group starts.

    A pair given twice is kept once. GraphBLAS groups them as it builds a matrix, far faster
    than numpy sorts them (0.39 s by `np.unique` against 0.02 s on a random tree of 1e6 nodes).
    """
    M = Matrix.from_coo(rows, cols, True, nrows=nrows, ncols=ncols)
    indptr, cols, _ = M.to_csr()
    indptr = indptr.astype(np.intp)
    starts = indptr[:-1][indptr[1:] > indptr[:-1]]
    return cols.astype(np.intp), np.r_[starts, indptr[-1]]


def block_node_ids(G):
    """`(nodes, starts)`: block `i` is `nodes[starts[i]:starts[i + 1]]`, each id once."""
    f, block, _ = _blocks(G)
    children = f.children
    n = len(f.parent)
    b = block[children]
    # A block's nodes are the ends of its forest edges: their lower ends, and the top one's parent.
    return _grouped(np.r_[b, b], np.r_[children, f.parent[children]], n, n)


def block_edge_ids(G):
    """`(us, vs, starts)`: block `i`'s edges are the pairs `us[s:e]`, `vs[s:e]` of its run `s:e`.

    The forest's edges, those off it, and each self-loop once, in a block of its node: the block
    of its forest edge up, or at a root, of one of its forest edges down. A self-loop at a node
    with no other edge is in no block.
    """
    f, block, later = _blocks(G)
    children = f.children
    parent = f.parent
    loops = G.get_property("diag").to_coo(values=False)[0].astype(np.intp)
    root_block = np.full(len(parent), -1)
    root_block[parent[children]] = block[children]
    loop_block = np.where(parent[loops] >= 0, block[loops], root_block[loops])
    kept = loop_block >= 0
    loops = loops[kept]
    us = np.concatenate([parent[children], f.off_u, loops])
    vs = np.concatenate([children, f.off_v, loops])
    b = np.concatenate([block[children], block[later], loop_block[kept]])
    edges, starts = _grouped(b, np.arange(len(b)), len(parent), len(b))
    return us[edges], vs[edges], starts


def is_biconnected(G):
    """Whether `G` has two nodes or more, all in one block, as NetworkX defines it."""
    n = len(G)
    if n < 2:
        return False
    degrees = G.get_property("degrees-")
    # A node of no edge, or among three nodes or more of one edge, leaves it in two blocks or none.
    if degrees.nvals < n or (n > 2 and degrees.reduce("min").get() < 2):
        return False
    f = _forest(G)
    if len(f.children) < n - 1:  # not connected
        return False
    _, block, _ = _blocks(G, f)
    return bool((block[f.children] == block[f.children[0]]).all())
