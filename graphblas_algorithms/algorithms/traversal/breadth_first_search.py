from math import ceil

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


def _levels(G, source, depth_limit, reverse=False):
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
