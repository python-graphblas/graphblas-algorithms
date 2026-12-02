from math import ceil

import numpy as np
from graphblas import Vector, replace
from graphblas.semiring import any_pair

from .._bfs import _bfs_parent_levels, _visited
from ..components._labels import _keys_by_id

__all__ = [
    "bfs_edges",
    "bfs_layers",
    "bfs_successors",
    "descendants_at_distance",
]


def _keys(G):
    # By id: a gather from an array, where a dict costs far more for ids that are not sorted.
    return G._cacheit("keys_by_id", _keys_by_id, G)[0]


def bfs_edges(G, source, *, reverse=False, depth_limit=None):
    """Yield the edges of a breadth-first tree from `source`, level by level.

    A node's parent is its neighbor on the level above that is first in node order; a level's
    edges are sorted by parent and then by child, in node order.
    """
    if depth_limit is not None and depth_limit < len(G):
        depth_limit = ceil(depth_limit)  # NetworkX walks on while `depth < depth_limit`
    keys = _keys(G)
    for child_ids, parent_ids in _bfs_parent_levels(
        G, source, cutoff=depth_limit, transpose=reverse
    ):
        order = np.lexsort((child_ids, parent_ids))
        yield from zip(
            keys[parent_ids[order]].tolist(), keys[child_ids[order]].tolist(), strict=True
        )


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
    """Yield the layers of a walk from `sources` as lists of nodes.

    The first layer is `list(set(sources))`, as NetworkX takes it, or `[sources]` for a node;
    a source not in `G` raises KeyError, the first in that order. A later layer comes in node
    order, which may differ from the order NetworkX reaches it in.
    """
    if sources in G:
        sources = [sources]
    layer = list(set(sources))
    key_to_id = G._key_to_id
    ids = [key_to_id[source] for source in layer]
    if not layer:
        return
    yield layer
    A = G.get_property("offdiag")
    n = A.nrows
    v = _visited(Vector(bool, size=n, name="bfs_layers"))
    q = Vector.from_coo(ids, True, size=n, name="q")
    any_pair_bool = any_pair[bool]
    keys = _keys(G)
    for _i in range(1, n):
        v(q.S) << True
        q(~v.S, replace) << any_pair_bool(q @ A)
        if q.nvals == 0:
            return
        yield keys[q.to_coo(values=False)[0]].tolist()


def descendants_at_distance(G, source, distance):
    index = G._key_to_id[source]
    A = G.get_property("offdiag")
    n = A.nrows
    q = Vector(bool, size=n, name=f"descendants_at_distance_{distance}")
    q[index] = True
    if distance == 0:
        return q
    v = _visited(Vector(bool, size=n, name="bfs_seen"))
    any_pair_bool = any_pair[bool]
    for _i in range(1, distance + 1):
        v(q.S) << True
        q(~v.S, replace) << any_pair_bool(q @ A)
        if q.nvals == 0:
            break
    return q
