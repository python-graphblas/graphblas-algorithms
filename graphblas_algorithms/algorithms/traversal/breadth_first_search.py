from itertools import pairwise

import numpy as np
from graphblas import Matrix, Vector

from .._bfs import by_level, walk

__all__ = [
    "bfs_edges",
    "bfs_layers",
    "bfs_successors",
    "descendants_at_distance",
]


def _tree(G, source, depth_limit, reverse=False):
    """`(nodes, parents)`, ids of the nodes a walk reaches and their parents, by level."""
    level, parent = walk(
        G,
        [G._key_to_id[source]],
        max_level=depth_limit,
        direction="in" if reverse else "out",
        with_parent=True,
    )
    _starts, nodes, parents = by_level(level, parent)
    return nodes, parents


def bfs_edges(G, source, *, reverse=False, depth_limit=None, sort_neighbors=None):
    """Yield the edges of a breadth-first tree from `source`, level by level.

    A node's parent is its neighbor on the level above that is first in node order; a level's
    edges come by child in node order. With `sort_neighbors`, a function that takes a node's
    neighbors and returns them in the order to visit them, the tree and the order are the ones
    that gives.
    """
    if sort_neighbors is not None:
        yield from _bfs_edges_sorted(G, source, reverse, depth_limit, sort_neighbors)
        return
    nodes, parents = _tree(G, source, depth_limit, reverse)
    keys = G.keys_by_id()
    yield from zip(keys[parents[1:]].tolist(), keys[nodes[1:]].tolist(), strict=True)


def _bfs_edges_sorted(G, source, reverse, depth_limit, sort_neighbors):
    # `sort_neighbors` is a Python function of one node's neighbors, so this walks a node at a time
    keys = G.keys_by_id()
    key_to_id = G._key_to_id
    indptr, indices, _ = (G.get_property("AT") if reverse else G._A).to_csr()
    seen = {source}
    level = [source]
    depth = 0
    while level and (depth_limit is None or depth < depth_limit):
        depth += 1
        next_level = []
        for parent in level:
            i = key_to_id[parent]
            neighbors = keys[indices[indptr[i] : indptr[i + 1]]].tolist()
            for child in sort_neighbors(iter(neighbors)):
                if child not in seen:
                    seen.add(child)
                    next_level.append(child)
                    yield parent, child
        level = next_level


def bfs_successors(G, source, *, depth_limit=None, sort_neighbors=None):
    """Yield `(node, children)` for each node of `bfs_edges`'s tree that has children.

    `source` always comes first, with an empty list if it has none.
    """
    if sort_neighbors is not None:
        children = {source: []}
        for parent, child in _bfs_edges_sorted(G, source, False, depth_limit, sort_neighbors):
            children.setdefault(parent, []).append(child)
        yield from children.items()
        return
    nodes, parents = _tree(G, source, depth_limit)
    k = len(nodes)
    place = np.empty(len(G), np.int64)
    place[nodes] = np.arange(k)
    # A row for each node reached, in the order of the walk, with its children
    tree = Matrix.from_coo(place[parents[1:]], nodes[1:], True, nrows=k, ncols=len(G))
    starts, children, _ = tree.to_csr()
    keys = G.keys_by_id()
    children = keys[children].tolist()
    starts = starts.tolist()
    yield source, children[: starts[1]]
    for node, start, stop in zip(keys[nodes[1:]].tolist(), starts[1:-1], starts[2:], strict=True):
        if start < stop:
            yield node, children[start:stop]


def bfs_layers(G, sources):
    """Yield lists of nodes: the nodes of `sources`, then the nodes one edge away, and so on.

    `sources` is a node or an iterable of them. Each list after the first is in node order.
    """
    if sources in G:
        sources = [sources]
    layer = list(set(sources))
    ids = G.list_to_ids(layer)
    if not layer:
        return
    yield layer
    level, _ = walk(G, ids)
    starts, nodes, _ = by_level(level)
    nodes = G.keys_by_id()[nodes].tolist()
    for start, stop in pairwise(starts[1:].tolist()):
        yield nodes[start:stop]


def descendants_at_distance(G, source, distance):
    """The nodes whose shortest path from `source` has `distance` edges, as a bool Vector."""
    level, _ = walk(G, [G._key_to_id[source]], max_level=distance)
    ids, levels = level.to_coo()
    return Vector.from_coo(ids[levels == distance], True, dtype=bool, size=level.size)
