from itertools import pairwise
from typing import NamedTuple

import numpy as np
from graphblas import Matrix, Vector, monoid, select

from graphblas_algorithms.classes.digraph import DiGraph

from .._bfs import _directions, by_level, walk
from .._helpers import as_graph, as_labels, node_id, rowwise

__all__ = [
    "bfs",
    "bfs_edges",
    "bfs_labeled_edges",
    "bfs_layers",
    "bfs_successors",
    "bfs_tree",
    "descendants_at_distance",
]

# A whole walk of this many nodes takes a few milliseconds, and stages would add a quarter
_WALKED_AT_ONCE = 2**13


def _in_stages(G, sources, max_level=None, **kwargs):
    """Yield `by_level` of the nodes past the sources: of 2 levels, of 14 more, and of the rest.

    So a caller who stops early does not wait for the whole walk.
    """
    if max_level is None:
        max_level = len(G)
    stop = 2 if len(G) > _WALKED_AT_ONCE else max_level
    found, done = None, 0
    while done < max_level:
        found = walk(G, sources, max_level=min(max_level, stop), resume=found, **kwargs)
        level, parent = found
        new = select.valuegt(level, done).new()
        if new.nvals == 0:
            return
        if parent is not None:
            parent = parent.dup(mask=new.S)
        starts, nodes, parents = by_level(new, parent)
        yield starts[done + 1 :], nodes, parents
        done = len(starts) - 2
        if done < stop:
            return
        # Most walks are over by level 16. A deeper one is much faster in one piece.
        stop = 16 if stop == 2 else max_level


class BFS(NamedTuple):
    level: Vector
    parent: Vector


def bfs(G, source, *, depth_limit=None):
    """How many edges each node is from `source`, and the node before it on a shortest path.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Edges are followed in their direction. Weights are not read.
    source : label
        One node. From several, `bfs_layers` starts at once, and `distances` from each.
    depth_limit : int, optional
        Go no further than this many edges.

    Returns
    -------
    level, parent : Vector
        Integers, with no entry for a node that was not reached. A parent is given by its row
        number, and `G.vector_to_dict(parent, values_are_keys=True)` gives the labels. Where
        several would do, it is the smallest. `source` is its own parent.
    """
    G = as_graph(G)
    return BFS(*walk(G, [node_id(G, source)], max_level=depth_limit, with_parent=True))


def _tree(G, source, depth_limit, sort_neighbors=None, *, direction="out"):
    """`(nodes, parents)`: the ids a walk reaches, in its order, and where it reached each from.

    The source comes first, as its own parent.
    """
    index = node_id(G, source)
    if sort_neighbors is not None:
        return _sorted_tree(G, index, depth_limit, sort_neighbors, direction)
    level, parent = walk(G, [index], max_level=depth_limit, direction=direction, with_parent=True)
    _starts, nodes, parents = by_level(level, parent)
    return nodes, parents


def _sorted_tree(G, index, depth_limit, sort_neighbors, direction):
    # `sort_neighbors` is a Python function of one node's neighbors, so this walks a node at a time
    keys = G.keys_by_id()
    key_to_id = G._key_to_id
    matrices = [push for push, _pull in _directions(G, direction)]
    A = matrices[0] if len(matrices) == 1 else monoid.any(matrices[0] | matrices[1]).new()
    indptr, indices, _ = A.to_csr()
    seen = {index}
    nodes, parents = [index], [index]
    start = depth = 0
    while start < len(nodes) and (depth_limit is None or depth < depth_limit):
        depth += 1
        level, start = nodes[start:], len(nodes)
        for i in level:
            neighbors = keys[indices[indptr[i] : indptr[i + 1]]].tolist()
            for child in sort_neighbors(iter(neighbors)):
                if (j := key_to_id[child]) not in seen:
                    seen.add(j)
                    nodes.append(j)
                    parents.append(i)
    return np.array(nodes), np.array(parents)


def _places(G, nodes):
    """Where each id is in `nodes`; anything for an id that is not there."""
    places = np.empty(len(G), np.int64)
    places[nodes] = np.arange(len(nodes))
    return places


def _tree_graph(G, nodes, parents):
    """The edges from `parents` to `nodes`, ids of `G`, as a DiGraph of `nodes` in that order.

    A node that is its own parent has none.
    """
    k = len(nodes)
    children = np.flatnonzero(nodes != parents)
    A = Matrix.from_coo(
        _places(G, nodes)[parents[children]], children, True, dtype=bool, nrows=k, ncols=k
    )
    names = G.keys_by_id()[nodes].tolist()
    return DiGraph(A, key_to_id=dict(zip(names, range(k), strict=True)))


def bfs_edges(G, source, *, direction="out", depth_limit=None, sort_neighbors=None):
    """Yield the edges of a breadth-first tree from `source`, level by level, as (parent, child).

    `direction` is how a directed graph's edges are followed: "out", "in" or "both" ways. The
    tree goes no further than `depth_limit` edges from `source`.

    A node's parent is its neighbor on the level above that is first in node order; a level's
    edges come by child in node order. With `sort_neighbors`, a function that takes a node's
    neighbors and returns them in the order to visit them, the tree and the order are the ones
    that gives.
    """
    G = as_graph(G)
    keys = G.keys_by_id()
    if sort_neighbors is None:
        stages = _in_stages(
            G,
            [node_id(G, source)],
            depth_limit,
            direction=direction,
            with_parent=True,
        )
    else:
        nodes, parents = _tree(G, source, depth_limit, sort_neighbors, direction=direction)
        stages = [(None, nodes[1:], parents[1:])]
    for _starts, nodes, parents in stages:
        yield from zip(keys[parents].tolist(), keys[nodes].tolist(), strict=True)


def bfs_successors(G, source, *, depth_limit=None, sort_neighbors=None):
    """Yield `(node, children)` for each node of `bfs_edges`'s tree that has children.

    `source` always comes first, with an empty list if it has none.
    """
    G = as_graph(G)
    nodes, parents = _tree(G, source, depth_limit, sort_neighbors)
    k = len(nodes)
    # A row for each node reached, with its children; both by their place in the walk
    tree = Matrix.from_coo(_places(G, nodes)[parents[1:]], np.arange(1, k), True, nrows=k, ncols=k)
    starts, children, _ = tree.to_csr()
    names = G.keys_by_id()[nodes]
    children = names[children].tolist()
    starts = starts.tolist()
    yield source, children[: starts[1]]
    for node, start, stop in zip(names[1:].tolist(), starts[1:-1], starts[2:], strict=True):
        if start < stop:
            yield node, children[start:stop]


def bfs_tree(G, source, *, direction="out", depth_limit=None, sort_neighbors=None):
    """The tree of `bfs_edges` as a DiGraph, with its nodes in the order of the walk.

    An edge goes from parent to child, whatever the `direction`. Row `i` of its matrix is node
    `list(result)[i]`, not row `i` of `G`.
    """
    G = as_graph(G)
    return _tree_graph(G, *_tree(G, source, depth_limit, sort_neighbors, direction=direction))


def bfs_labeled_edges(G, sources):
    """`(tails, heads, labels)`: the edges out of each node a search from `sources` reaches.

    `sources` is a list of labels or a Vector. The first two arrays hold row numbers;
    `G.list_to_keys(tails)` gives the labels. The last holds strings: "tree" for the edge a node was
    first reached by, "level" for an edge between nodes equally far from the sources, "forward" for
    any other edge to a node farther away, and "reverse" for one to a nearer node. An undirected
    graph's edges are given once, so none is "reverse".
    """
    G = as_graph(G)
    level, parent = walk(G, G.list_to_ids(sources), with_parent=True)
    starts, nodes, parents = by_level(level, parent)
    places = _places(G, nodes)
    depths = np.repeat(np.arange(len(starts) - 1), np.diff(starts.astype(np.int64)))
    # From here on a node is its place in the walk
    tails, heads, _ = rowwise(G._A[nodes, :].new()).to_coo(values=False)
    heads = places[heads]
    farther = np.sign(depths[heads] - depths[tails])
    labels = np.array(["level", "forward", "reverse"], object)[farther]
    labels[(places[parents][heads] == tails) & (farther == 1)] = "tree"
    if not G.is_directed():
        once = (farther == 1) | ((farther == 0) & (tails <= heads))
        tails, heads, labels = tails[once], heads[once], labels[once]
    return nodes[tails], nodes[heads], labels


def bfs_layers(G, sources):
    """Yield lists of nodes: the nodes of `sources`, then the nodes one edge away, and so on.

    `sources` is a label, a list of labels or a Vector. Each list after the first is in row order.
    """
    G = as_graph(G)
    if sources in G:
        sources = [sources]
    layer = list(set(as_labels(G, sources)))
    ids = G.list_to_ids(layer)
    if not layer:
        return
    yield layer
    keys = G.keys_by_id()
    for starts, nodes, _ in _in_stages(G, ids):
        nodes = keys[nodes].tolist()
        for start, stop in pairwise(starts.tolist()):
            yield nodes[start:stop]


def descendants_at_distance(G, source, distance):
    """The nodes whose shortest path from `source` has `distance` edges, as a bool Vector."""
    G = as_graph(G)
    level, _ = walk(G, [node_id(G, source)], max_level=distance)
    ids, levels = level.to_coo()
    return Vector.from_coo(
        ids[levels == distance],
        True,
        dtype=bool,
        size=level.size,
        name="descendants_at_distance",
    )
