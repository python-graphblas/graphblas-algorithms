import numbers
from math import ceil

import numpy as np
from graphblas import Matrix, Vector, indexunary, replace, semiring
from graphblas.semiring import any_pair

from graphblas_algorithms.classes.digraph import DiGraph

from .._bfs import _adjacency, _bfs_parent_levels, _visited
from ..components._labels import _keys_by_id
from .edgebfs import _csr, _rows

__all__ = [
    "bfs_edges",
    "bfs_labeled_edges",
    "bfs_layers",
    "bfs_predecessors",
    "bfs_successors",
    "bfs_tree",
    "descendants_at_distance",
]

# The kinds of edge `bfs_labeled_edges` gives, in the order of NetworkX's names for them.
TREE_EDGE, LEVEL_EDGE, FORWARD_EDGE, REVERSE_EDGE = range(4)


def _levels(G, source, depth_limit, reverse=False):
    if depth_limit is not None and not depth_limit >= 0:
        # NetworkX walks no level for a limit below 0, -inf or NaN alike.
        return iter(())
    if depth_limit is not None and depth_limit < len(G):
        depth_limit = ceil(depth_limit)  # NetworkX walks on while `depth < depth_limit`
    return _bfs_parent_levels(G, source, cutoff=depth_limit, transpose=reverse)


def bfs_edges(G, source, *, reverse=False, depth_limit=None):
    """Yield the edges of a breadth-first tree from `source`, level by level.

    A node's parent is its neighbor on the level above that is first in node order; a level's
    edges come by child in node order.
    """
    id_to_key = G.id_to_key
    for child_ids, parent_ids in _levels(G, source, depth_limit, reverse):
        for parent_id, child_id in zip(parent_ids.tolist(), child_ids.tolist(), strict=True):
            yield id_to_key[parent_id], id_to_key[child_id]


def bfs_successors(G, source, *, depth_limit=None):
    """Yield `(node, children)` for each node of `bfs_edges`'s tree that has children.

    A level's parents come in node order, each with its children in node order. `(source, [])`
    when the source has none, as NetworkX does; the source is yielded as given.
    """
    id_to_key = G.id_to_key
    index = G._key_to_id[source]
    any_level = False
    for child_ids, parent_ids in _levels(G, source, depth_limit):
        any_level = True
        # Stable, so each parent's children stay in node order, as the level gives them.
        order = np.argsort(parent_ids, kind="stable")
        parent_ids = parent_ids[order]
        children = [id_to_key[child_id] for child_id in child_ids[order].tolist()]
        starts = [0, *(np.flatnonzero(parent_ids[1:] != parent_ids[:-1]) + 1).tolist()]
        for start, stop in zip(starts, [*starts[1:], len(children)], strict=True):
            parent_id = int(parent_ids[start])
            parent = source if parent_id == index else id_to_key[parent_id]
            yield parent, children[start:stop]
    if not any_level:
        yield source, []


def bfs_predecessors(G, source, *, depth_limit=None):
    """Yield `(child, parent)` for each edge of `bfs_edges`'s tree, in its order.

    The source is yielded as given, as NetworkX does.
    """
    keys, _places = G._cacheit("keys_by_id", _keys_by_id, G)
    first = True
    for child_ids, parent_ids in _levels(G, source, depth_limit):
        children = keys[child_ids].tolist()
        if first:
            # Every node of the first level is the source's child.
            first = False
            yield from zip(children, [source] * len(children), strict=True)
        else:
            yield from zip(children, keys[parent_ids].tolist(), strict=True)


def bfs_tree(G, source, *, reverse=False, depth_limit=None):
    """`bfs_edges`'s tree as a DiGraph of this backend: an edge from each parent to its child.

    Its nodes are the source, as given, then each level's nodes in node order, as `bfs_edges`
    yields them; its edges carry no values.
    """
    index = G._key_to_id[source]
    order = [np.array([index], np.int64)]
    parents = [np.empty(0, np.int64)]
    for child_ids, parent_ids in _levels(G, source, depth_limit, reverse):
        order.append(child_ids.astype(np.int64))
        parents.append(parent_ids.astype(np.int64))
    order = np.concatenate(order)
    k = len(order)
    renumber = np.empty(len(G), np.int64)
    renumber[order] = np.arange(k)
    A = Matrix.from_coo(
        renumber[np.concatenate(parents)],
        renumber[order[1:]],
        True,
        dtype=bool,
        nrows=k,
        ncols=k,
        name="bfs_tree",
    )
    keys, _places = G._cacheit("keys_by_id", _keys_by_id, G)
    names = keys[order].tolist()
    names[0] = source
    return DiGraph(A, key_to_id=dict(zip(names, range(k), strict=True)))


def _parent_levels(G, source_ids):
    """Yield `(child_ids, parent_ids)` for each level below the nodes `source_ids`, nearest first.

    `_bfs_parent_levels`'s walk from several sources, each node reached getting the neighbor on
    the level above that the walk takes first: a source in the order given, then a node in node
    order. So the first level's values are the sources' places in `source_ids`, mapped back.
    """
    A = _adjacency(G)
    n = A.nrows
    seen = _visited(Vector(bool, n, name="seen"))
    seen.build(source_ids, np.ones(len(source_ids), bool))
    q = Vector.from_coo(source_ids, np.arange(len(source_ids)), size=n, name="q")
    min_first = semiring.min_first[int]
    own_index = indexunary.index[int]
    first = True
    while True:
        q(~seen.S, replace) << min_first(q @ A)
        if q.nvals == 0:
            return
        seen(q.S) << True
        child_ids, parent_ids = q.to_coo()
        if first:
            first, parent_ids = False, source_ids[parent_ids]
        yield child_ids, parent_ids
        q << own_index(q)


def bfs_labeled_edges(G, source_ids):
    """Yield `(tails, heads, labels)`, as ids: the edges NetworkX's `bfs_labeled_edges` yields.

    `source_ids` are unique ids, in the order given. The walk is `_parent_levels`'s, so the
    tree is `bfs_edges`'s for one source. Each node reached, the sources first, then each level
    in node order, gives its edges by the node order of their heads: TREE_EDGE to a child,
    LEVEL_EDGE within a level, FORWARD_EDGE to the level below otherwise, and REVERSE_EDGE
    back up, which an undirected graph leaves out, as it gives a level edge once, from the end
    reached first. A self-loop is a level edge.

    The walk goes as far as the edges asked for need, as NetworkX's does, so a caller that
    stops early, as NetworkX's `girth` does, leaves the rest undone. The first part is the
    sources' edges; each later part holds whole levels, about twice as many nodes as the one
    before it, and is labelled once the level after it is known.
    """
    n = len(G)
    csr = _csr(G, False)
    depth = np.full(n, -1, np.int64)
    parent = np.full(n, -1, np.int64)
    position = np.empty(n, np.int64)  # in the walk's order, for an undirected level edge
    depth[source_ids] = 0
    position[source_ids] = np.arange(len(source_ids))
    placed = len(source_ids)

    def labelled(levels):
        tails, heads = _rows(*csr, np.concatenate(levels))
        tail_depth, head_depth = depth[tails], depth[heads]
        labels = np.where(
            tail_depth == head_depth,
            LEVEL_EDGE,
            np.where(tail_depth < head_depth, FORWARD_EDGE, REVERSE_EDGE),
        )
        labels[parent[heads] == tails] = TREE_EDGE
        if not G.is_directed():
            keep = (labels != REVERSE_EDGE) & (
                (labels != LEVEL_EDGE) | (position[tails] <= position[heads])
            )
            tails, heads, labels = tails[keep], heads[keep], labels[keep]
        return tails, heads, labels

    pending, size, part = [source_ids], len(source_ids), 1
    for level, (child_ids, parent_ids) in enumerate(_parent_levels(G, source_ids), 1):
        child_ids = child_ids.astype(np.int64)
        depth[child_ids] = level
        parent[child_ids] = parent_ids
        position[child_ids] = np.arange(placed, placed + len(child_ids))
        placed += len(child_ids)
        # The heads of the pending levels all have their depths now.
        if size >= part:
            yield labelled(pending)
            pending, size, part = [], 0, 2 * size
        pending.append(child_ids)
        size += len(child_ids)
    yield labelled(pending)


def bfs_layers(G, sources):
    if sources in G:
        sources = [sources]
    ids = G.list_to_ids(sources)
    if ids is None or len(ids) == 0:
        return
    A = G.get_property("offdiag")
    n = A.nrows
    v = _visited(Vector(bool, size=n, name="bfs_layers"))
    q = Vector.from_coo(ids, True, size=n, name="q")
    any_pair_bool = any_pair[bool]
    yield q.dup(name="bfs_layer_0")
    for i in range(1, n):
        v(q.S) << True
        q(~v.S, replace) << any_pair_bool(q @ A)
        if q.nvals == 0:
            return
        yield q.dup(name=f"bfs_layer_{i}")


def descendants_at_distance(G, source, distance):
    """The nodes on the level `i` of a walk from `source` for which `i == distance`.

    NetworkX's test, level by level, so a float or a fraction equal to a level gives it, and a
    distance no level equals gives no node: one below 0, between two levels, infinite, NaN, or
    not a number. A real number stops the walk once the levels pass it.
    """
    index = G._key_to_id[source]
    A = G.get_property("offdiag")
    n = A.nrows
    q = Vector(bool, size=n, name="descendants_at_distance")
    q[index] = True
    ordered = isinstance(distance, numbers.Real)
    if ordered and not distance >= 0:
        # Below 0, -inf or NaN: no level equals it.
        q.clear()
        return q
    v = _visited(Vector(bool, size=n, name="bfs_seen"))
    any_pair_bool = any_pair[bool]
    level = 0
    while True:
        if level == distance:  # NetworkX's test, which a NumPy array answers by its truth
            return q
        if ordered and level > distance:
            break  # between two levels
        v(q.S) << True
        q(~v.S, replace) << any_pair_bool(q @ A)
        if q.nvals == 0:
            return q  # past the last level
        level += 1
    q.clear()
    return q
