from itertools import pairwise

import numpy as np
from graphblas import Matrix, Vector, binary, replace, semiring

from .._bfs import _directions, _visited, by_level, walk, walk_each
from ..exceptions import NoPath

__all__ = [
    "all_pairs_shortest_path",
    "all_pairs_shortest_path_length",
    "bidirectional_shortest_path",
    "predecessor",
    "single_source_shortest_path",
    "single_source_shortest_path_length",
    "single_target_shortest_path",
    "single_target_shortest_path_length",
]

# A batch of searches holds up to this many (source, node) pairs.
_PAIRS_PER_BATCH = 2**22
# How many levels a search for one path takes from both ends before it searches from one.
_LEVELS_FROM_BOTH_ENDS = 32


def single_source_shortest_path_length(G, source, cutoff=None):
    """The fewest edges on a path from the node labeled `source` to each node.

    An integer Vector, 0 at `source`. A node has no entry if it is not reached, or only by more than
    `cutoff` edges.
    """
    return walk(G, [G._key_to_id[source]], max_level=cutoff)[0]


def single_target_shortest_path_length(G, target, cutoff=None):
    """The fewest edges on a path from each node to the node labeled `target`.

    An integer Vector, 0 at `target`. A node has no entry if it does not reach `target`, or only by
    more than `cutoff` edges.
    """
    return walk(G, [G._key_to_id[target]], max_level=cutoff, direction="in")[0]


def all_pairs_shortest_path_length(G, cutoff=None, *, nodes=None):
    """The fewest edges on a path from each node, or each of `nodes`, to every node.

    An integer Matrix with a row for each start and a column for each end. A missing entry means
    that there is no path, or none of at most `cutoff` edges. The rows are in the order of `nodes`,
    a list of labels, or by default in row order. Without a `cutoff` or `nodes`, a connected graph
    fills all `n**2` entries.
    """
    return walk_each(G, G.list_to_ids(nodes), max_level=cutoff)[0]


def paths_in_trees(names, nodes, parents, *, roots=1, toward=False):
    """Each node's path from the root of its tree, or with `toward` its path to it, by node.

    `names` holds every node by id. `nodes` holds the ids of the first `roots` nodes, which are
    the roots, and then of the others, each after its parent. `parents` is in the same order.
    """
    places = np.empty(len(names), np.int64)
    places[nodes] = np.arange(len(nodes))
    nodes = names[nodes].tolist()
    paths = [[node] for node in nodes[:roots]]
    for node, i in zip(nodes[roots:], places[parents[roots:]].tolist(), strict=True):
        paths.append([node, *paths[i]] if toward else [*paths[i], node])
    return dict(zip(nodes, paths, strict=True))


def _paths_of_one(G, node, cutoff, direction):
    index = G._key_to_id[node]
    level, parent = walk(G, [index], max_level=cutoff, direction=direction, with_parent=True)
    _starts, nodes, parents = by_level(level, parent)
    return paths_in_trees(G.keys_by_id(), nodes, parents, toward=direction == "in")


def single_source_shortest_path(G, source, cutoff=None):
    """A shortest path from `source` to each node it reaches: a dict of lists of nodes.

    The nodes are in order of distance. `cutoff` is the most edges a path may have.
    """
    return _paths_of_one(G, source, cutoff, "out")


def single_target_shortest_path(G, target, cutoff=None):
    """A shortest path to `target` from each node that reaches it: a dict of lists of nodes."""
    return _paths_of_one(G, target, cutoff, "in")


def all_pairs_shortest_path(G, cutoff=None):
    """Yield `(node, single_source_shortest_path(G, node, cutoff))` for each node.

    The searches run many at a time, which is faster than one by one.
    """
    names = G.keys_by_id()
    ids = np.fromiter(G._key_to_id.values(), np.uint64, len(G))
    size = max(1, _PAIRS_PER_BATCH // max(len(G), 1))
    for start in range(0, len(ids), size):
        batch = ids[start : start + size]
        levels, parents = walk_each(G, batch, max_level=cutoff, with_parent=True)
        starts, nodes, levels = levels.to_csr()
        parents = parents.to_csr()[2]
        for source, (i, j) in zip(batch.tolist(), pairwise(starts.tolist()), strict=True):
            order = np.argsort(levels[i:j], kind="stable")
            paths = paths_in_trees(names, nodes[i:j][order], parents[i:j][order])
            yield names[source], paths


def bidirectional_shortest_path(G, source, target):
    """A shortest path from `source` to `target`, as a list of nodes. Raises NoPath if none."""
    # TODO: have this raise NodeNotFound?
    if source not in G or target not in G:
        raise KeyError(f"Either source {source} or target {target} is not in G")  # NodeNotFound
    src, dst = G._key_to_id[source], G._key_to_id[target]
    # Search from both ends, the one with fewer nodes to go on from first. In a network where
    # everything is near, the two meet after reaching few of the nodes.
    n = len(G)
    ends = []
    for index, direction in ((src, "out"), (dst, "in")):
        frontier = Vector.from_coo([index], index, dtype=int, size=n)
        [(A, _)] = _directions(G, direction)
        ends.append((frontier, _visited(frontier.dup()), A))
    (_, from_src, _), (_, to_dst, _) = ends
    step = semiring.ss.min_secondi
    middle = [src] if src == dst else []
    for _i in range(_LEVELS_FROM_BOTH_ENDS):
        if len(middle) > 0:
            break
        frontier, reached, A = min(ends, key=lambda end: end[0].nvals)
        frontier(~reached.S, replace) << step(frontier @ A)
        if frontier.nvals == 0:
            raise NoPath(f"No path between {source} and {target}.")
        reached(frontier.S) << frontier
        middle = binary.pair(from_src & to_dst).new().to_coo(values=False)[0]
    if len(middle) > 0:
        ids = follow(from_src.get, int(middle[0]))[::-1] + follow(to_dst.get, int(middle[0]))[1:]
    else:
        # The ends are far apart, and one search handles many small levels faster.
        parent = walk(G, [src], target=dst, with_parent=True)[1]
        if dst not in parent:
            raise NoPath(f"No path between {source} and {target}.")
        ids, parents = parent.to_coo()
        parent_of = np.empty(n, np.int64)
        parent_of[ids] = parents
        ids = follow(memoryview(parent_of).__getitem__, dst)[::-1]
    return G.list_to_keys(ids)


def follow(parent_of, node):
    """The ids from `node` up to the node that is its own parent."""
    ids = [node]
    while (parent := parent_of(node)) != node:
        node = parent
        ids.append(node)
    return ids


def predecessor(G, source, cutoff=None):
    """`(predecessors, level)`, dicts by node in order of distance from `source`.

    The predecessors of a node are all the nodes before it on a shortest path from `source`,
    and its level is the number of edges on one.
    """
    level = walk(G, [G._key_to_id[source]], max_level=cutoff)[0]
    ids, levels = level.to_coo()
    level_of = np.full(len(G), -2)  # -2: not reached
    level_of[ids] = levels
    rows, heads, _ = G._A[ids, :].new().to_coo(values=False)
    tails = ids[rows]
    keep = level_of[tails] + 1 == level_of[heads]
    return by_nearest(G, ids, levels, tails[keep], heads[keep])


def by_nearest(G, ids, lengths, tails, heads):
    """`(predecessors, length)`, dicts by node, the nearest first.

    `lengths` has the length to each of `ids`, the nodes reached. `tails` and `heads` are the
    edges on shortest paths.
    """
    # A row for each node, with its predecessors
    into = Matrix.from_coo(heads, tails, True, nrows=len(G), ncols=len(G))
    order = np.argsort(lengths, kind="stable")
    starts, preds, _ = into[ids[order], :].new().to_csr()
    keys = G.keys_by_id()
    nodes, preds = keys[ids[order]].tolist(), keys[preds].tolist()
    preds = [preds[i:j] for i, j in pairwise(starts.tolist())]
    return (
        dict(zip(nodes, preds, strict=True)),
        dict(zip(nodes, lengths[order].tolist(), strict=True)),
    )
