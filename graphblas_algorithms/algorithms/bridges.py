"""Bridges by Tarjan and Vishkin's method, with no walk that takes a step per level.

A spanning forest comes from Boruvka's rounds, and each tree's Euler tour, ranked by pointer
jumping, numbers its nodes in preorder and gives each subtree's size. A subtree is then a run of
preorder numbers, and the tree edge above it is a bridge iff no non-tree edge leaves that run:
the least and greatest numbers its nodes reach by one lie inside it. Every step is a numpy pass,
and how many there are grows with log n, not with how deep the trees are; a breadth-first
search takes a step per level, and a path graph has as many levels as nodes.
"""

from collections import namedtuple

import numpy as np
from graphblas import Vector, replace
from graphblas.semiring import any_pair

from .components._labels import _keys_by_id

__all__ = ["bridge_ids", "has_bridges"]


def _spanning_forest(n, us, vs):
    """Which edges `us[i]`-`vs[i]` make a spanning forest, and each node's tree, named by a node.

    Boruvka's rounds, with an edge's position as its weight: each tree takes the first edge
    that leaves it. With weights all different, the edges taken close no cycle, except that two
    trees may take the same edge. Each round at least halves the trees that have an edge out.
    """
    in_forest = np.zeros(len(us), bool)
    label = np.arange(n)
    edges = np.arange(len(us))
    lu, lv = us, vs  # The trees at each end
    while True:
        crossing = lu != lv
        edges, lu, lv = edges[crossing], lu[crossing], lv[crossing]
        k = len(edges)
        if k == 0:
            return in_forest, label
        first = np.full(n, k)
        place = np.arange(k)
        np.minimum.at(first, lu, place)
        np.minimum.at(first, lv, place)
        hooked = np.flatnonzero(first < k)
        taken = first[hooked]
        in_forest[edges[taken]] = True
        target = np.where(lu[taken] == hooked, lv[taken], lu[taken])
        parent = np.arange(n)
        parent[hooked] = target
        # Two trees that took the same edge point at each other; the smaller stays a root.
        mutual = (parent[target] == hooked) & (hooked < target)
        parent[hooked[mutual]] = hooked[mutual]
        while True:
            grand = parent[parent]
            if np.array_equal(grand, parent):
                break
            parent = grand
        label = parent[label]
        lu = parent[lu]
        lv = parent[lv]


def _euler_tours(n, tu, tv, label):
    """The arcs of the forest `tu[i]`-`tv[i]` as `(src, dst, after, twin, roots)`.

    Arc `i` and arc `i + t` are the two ways along forest edge `i`, so `twin` maps each to the
    other; `after` counts the arcs that follow each arc in its tree's tour. A tree's tour starts
    at its label along its first arc, and `roots` holds those labels in order.
    """
    t = len(tu)
    src = np.concatenate([tu, tv])
    dst = np.concatenate([tv, tu])
    twin = np.concatenate([np.arange(t, 2 * t), np.arange(t)])
    order = np.argsort(src, kind="stable")
    place = np.empty(2 * t, np.intp)
    place[order] = np.arange(2 * t)
    degree = np.bincount(src, minlength=n)
    stop = np.cumsum(degree)
    start = stop - degree
    # The arc after `u -> v` is the arc out of `v` that follows `v -> u`, round `v`'s arcs.
    nxt = place[twin] + 1
    wrap = nxt == stop[dst]
    nxt[wrap] = start[dst[wrap]]
    succ = np.empty(2 * t + 1, np.intp)
    succ[: 2 * t] = order[nxt]
    end = 2 * t
    succ[end] = end
    roots = np.flatnonzero((label == np.arange(n)) & (degree > 0))
    # Cut each tour where it would come back round to its root's first arc.
    succ[twin[order[stop[roots] - 1]]] = end
    after = (succ != end).astype(np.intp)
    while True:
        after += after[succ]
        succ = succ[succ]
        if (succ == end).all():
            return src, dst, after[:-1], twin, roots


def _entries_by_row(A):
    """`A`'s entries as `(rows, cols)`, each row's entries together, however `A` is stored.

    `to_coo` lists them in the order the matrix keeps them: by row, or by column in a matrix
    stored by column, hypersparse, bitmap or not.
    """
    rows, cols, _ = A.to_coo(values=False)
    rows = rows.astype(np.intp)
    cols = cols.astype(np.intp)
    if len(rows) > 1 and (rows[1:] < rows[:-1]).any():
        order = np.argsort(rows, kind="stable")
        rows = rows[order]
        cols = cols[order]
    return rows, cols


_Forest = namedtuple("_Forest", "label parent pre size children least greatest off_u off_v")


def _forest_numbers(n, rows, cols):
    """A spanning forest in preorder, and what each subtree reaches.

    The graph has `n` nodes and the edges `rows[i]`-`cols[i]` both ways, no self-loop, with
    each row's entries together, as `_entries_by_row` gives them. By node id: `label`, the
    node's tree; `parent`, -1 at a root; `pre`, the preorder number, -1 in a tree of one node;
    and `size`, the number of nodes in the subtree. `children` are the nodes below the forest's
    edges, and `least` and `greatest`, by child, the least and greatest numbers that the
    child's subtree reaches by an edge other than the child's edge up. `off_u` and `off_v` are
    the edges off the forest, with `off_u < off_v`.
    """
    upper = rows < cols
    us = rows[upper]
    vs = cols[upper]
    in_forest, label = _spanning_forest(n, us, vs)
    src, dst, after, twin, roots = _euler_tours(n, us[in_forest], vs[in_forest], label)
    down = after > after[twin]
    parent = np.full(n, -1)
    parent[dst[down]] = src[down]
    size = np.zeros(n, np.intp)
    size[dst[down]] = (after[down] - after[twin[down]] + 1) // 2
    # Preorder numbers: trees of two or more nodes in a row, in the order of their roots, and
    # a node's number is its tree's first plus the arcs down in the tour up to its own.
    tree_size = np.bincount(label, minlength=n)[roots]
    size[roots] = tree_size
    arcs_through = np.cumsum(2 * (tree_size - 1))
    tree_of = np.empty(n, np.intp)
    tree_of[roots] = np.arange(len(roots))
    arc_tree = tree_of[label[src]]
    tour_place = arcs_through[arc_tree] - 1 - after
    down_seen = np.zeros(len(src), np.intp)
    down_seen[tour_place[down]] = 1
    down_seen = np.cumsum(down_seen)
    pre = np.full(n, -1)
    pre[roots] = (arcs_through - 2 * (tree_size - 1)) // 2 + np.arange(len(roots))
    pre[dst[down]] = down_seen[tour_place[down]] + arc_tree[down]
    # The least and greatest numbers each node reaches by an edge other than its tree edge up.
    keep = cols != parent[rows]
    rows = rows[keep]
    reach = pre[cols[keep]]
    # Indexed by preorder number, which runs over the nodes of trees of two or more nodes.
    low = np.arange(np.count_nonzero(pre >= 0))
    high = low.copy()
    if len(rows) > 0:
        firsts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        at = pre[rows[firsts]]
        low[at] = np.minimum(low[at], np.minimum.reduceat(reach, firsts))
        high[at] = np.maximum(high[at], np.maximum.reduceat(reach, firsts))
    children = dst[down]
    first = pre[children]
    span = size[children]
    least, greatest = _range_min_max(low, high, first, span)
    return _Forest(
        label, parent, pre, size, children, least, greatest, us[~in_forest], vs[~in_forest]
    )


def _bridge_ids(n, rows, cols):
    """The bridges as `(parents, children)` of a spanning forest, and each node's tree label.

    The graph is as `_forest_numbers` takes it.
    """
    f = _forest_numbers(n, rows, cols)
    first = f.pre[f.children]
    is_bridge = (f.least >= first) & (f.greatest < first + f.size[f.children])
    return f.parent[f.children[is_bridge]], f.children[is_bridge], f.label


def _range_min_max(low, high, first, span):
    """`low[first[i] : first[i] + span[i]].min()` and `high`'s max likewise, for each `i`.

    A sparse table built a level at a time: at level `j`, `low[i]` is the least of the `2**j`
    values from `i`, and each run of `2**j` to `2**(j + 1) - 1` values is two such windows.
    """
    least = np.empty(len(first), low.dtype)
    greatest = np.empty(len(first), high.dtype)
    if len(first) == 0:
        return least, greatest
    level = np.frexp(span)[1] - 1  # floor(log2(span)), exact for spans below 2**53
    order = np.argsort(level, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(level))]
    for j in range(len(bounds) - 1):
        which = order[bounds[j] : bounds[j + 1]]
        if len(which) > 0:
            left = first[which]
            right = left + span[which] - (1 << j)
            least[which] = np.minimum(low[left], low[right])
            greatest[which] = np.maximum(high[left], high[right])
        if j + 2 < len(bounds):
            step = 1 << j
            low = np.minimum(low[:-step], low[step:])
            high = np.maximum(high[:-step], high[step:])
    return least, greatest


def _component_ids(A, index, steps):
    """The ids of node `index`'s component in order, or None if it reaches over `steps` levels.

    A breadth-first walk takes a step per level, so it ends soon on a component of few levels,
    as a small one has, and is cut short on a deep one.
    """
    seen = Vector(bool, A.nrows)
    front = Vector(bool, A.nrows)
    seen[index] = True
    front[index] = True
    for _ in range(steps + 1):  # the last step finds the front empty
        front(~seen.S, replace) << any_pair[bool](front @ A)
        if front.nvals == 0:
            return seen.to_coo(values=False)[0].astype(np.intp)
        seen(front.S) << True
    return None


def bridge_ids(G, root=None):
    """The bridges as arrays `(us, vs)` of node ids, sorted by `us` and then `vs` in node order.

    `u` comes before `v` in `G`'s node order, which is id order in a graph converted from
    NetworkX but not in every graph an operator builds. With `root`, those of `root`'s
    component only: a walk from `root` finds the component, and if it has under half the nodes
    only its edges are searched. A walk cut short after about 2 log2(n) levels, or a component
    of half the nodes or more, searches the whole graph and keeps the component's bridges.
    Self-loops are never bridges. Not named `bridges`, which would hide this module behind the
    function in `algorithms`.
    """
    n = len(G)
    A = G.get_property("offdiag")
    ids = None
    if root is not None:
        index = G._key_to_id[root]
        ids = _component_ids(A, index, 2 * n.bit_length())
    if ids is not None and 2 * len(ids) < n:
        parents, children, _ = _bridge_ids(len(ids), *_entries_by_row(A[ids, ids].new()))
        parents = ids[parents]
        children = ids[children]
    else:
        parents, children, label = _bridge_ids(n, *_entries_by_row(A))
        if root is not None:
            keep = label[children] == label[index]
            parents = parents[keep]
            children = children[keep]
    _, places = G._cacheit("keys_by_id", _keys_by_id, G)
    at_parent = parents if places is None else places[parents]
    at_child = children if places is None else places[children]
    swap = at_parent > at_child
    us = np.where(swap, children, parents)
    vs = np.where(swap, parents, children)
    order = np.lexsort((np.maximum(at_parent, at_child), np.minimum(at_parent, at_child)))
    return us[order], vs[order]


def has_bridges(G, root=None):
    return len(bridge_ids(G, root)[0]) > 0
