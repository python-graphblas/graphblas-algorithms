import itertools

import numpy as np
from graphblas import Vector, replace
from graphblas.semiring import any_pair

from .._bfs import _bfs_parent_levels, _visited

__all__ = [
    "bfs_edges",
    "bfs_layers",
    "bfs_successors",
    "descendants_at_distance",
]


def bfs_edges(G, source, *, reverse=False, depth_limit=None):
    """Yield the edges of a breadth-first tree from `source`, level by level.

    A node's parent is its neighbor on the level above that is first in node order; a level's
    edges are sorted by parent and then by child, in node order.
    """
    id_to_key = G.id_to_key
    # NetworkX walks on while `depth < depth_limit`, the rule `_get_cutoff` reads.
    for child_ids, parent_ids in _bfs_parent_levels(
        G, source, cutoff=depth_limit, transpose=reverse
    ):
        order = np.lexsort((child_ids, parent_ids))
        for parent_id, child_id in zip(
            parent_ids[order].tolist(), child_ids[order].tolist(), strict=True
        ):
            yield id_to_key[parent_id], id_to_key[child_id]


def bfs_successors(G, source, *, depth_limit=None):
    """Yield `(node, children)` for each node of `bfs_edges`'s tree that has children.

    `(source, [])` when the source has none, as NetworkX does.
    """
    parent, children = source, []
    for p, c in bfs_edges(G, source, depth_limit=depth_limit):
        if p != parent:
            yield parent, children
            parent, children = p, []
        children.append(c)
    yield parent, children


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
    index = G._key_to_id[source]
    A = G.get_property("offdiag")
    n = A.nrows
    q = Vector(bool, size=n, name=f"descendants_at_distance_{distance}")
    q[index] = True
    # NetworkX gives the layer `i` for which `i == distance`, so none for 2.5, NaN, inf or -1:
    # those walk until the layers run out, as NetworkX's do.
    if distance == 0:
        return q
    v = _visited(Vector(bool, size=n, name="bfs_seen"))
    any_pair_bool = any_pair[bool]
    for i in itertools.count(1):
        v(q.S) << True
        q(~v.S, replace) << any_pair_bool(q @ A)
        if q.nvals == 0 or i == distance:
            return q
