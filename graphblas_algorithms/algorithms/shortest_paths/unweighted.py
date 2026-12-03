from itertools import chain

import numpy as np
from graphblas import Matrix, Vector, binary, indexunary, replace, select, semiring
from graphblas.semiring import any_pair

from .._bfs import (
    _adjacency,
    _bfs_level,
    _bfs_levels,
    _bfs_parent_levels,
    _get_cutoff,
    _visited,
)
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

# The ids a batch of walks in `all_pairs_shortest_path` may hold, about 16 bytes each.
_BATCH_ENTRIES = 2**20
# The fewest nodes of a level whose paths `_paths` builds in an array (measured: a level of a
# few thousand nodes is where an array starts to cost less than a list per path).
_ARRAY_LEVEL = 4096


def single_source_shortest_path_length(G, source, cutoff=None):
    return _bfs_level(G, source, cutoff=cutoff)


def single_target_shortest_path_length(G, target, cutoff=None):
    return _bfs_level(G, target, cutoff=cutoff, transpose=True)


def all_pairs_shortest_path_length(G, cutoff=None, *, nodes=None, expand_output=False):
    D = _bfs_levels(G, nodes, cutoff=cutoff)
    if nodes is not None and expand_output and D.ncols != D.nrows:
        ids = G.list_to_ids(nodes)
        rv = Matrix(D.dtype, D.ncols, D.ncols, name=D.name)
        rv[ids, :] = D
        return rv
    return D


def bidirectional_shortest_path_length(G, source, target):
    # Perform bidirectional BFS from source to target and target to source
    # TODO: have this raise NodeNotFound?
    if source not in G or target not in G:
        raise KeyError(f"Either source {source} or target {target} is not in G")  # NodeNotFound
    src = G._key_to_id[source]
    dst = G._key_to_id[target]
    if src == dst:
        return 0
    A = G.get_property("offdiag")
    AT = _adjacency(G, transpose=True)
    q_src = Vector(bool, size=A.nrows, name="q_src")
    q_src[src] = True
    seen_src = _visited(q_src.dup(name="seen_src"))
    q_dst = Vector(bool, size=A.nrows, name="q_dst")
    q_dst[dst] = True
    seen_dst = _visited(q_dst.dup(name="seen_dst", clear=True))
    any_pair_bool = any_pair[bool]
    for i in range(1, A.nrows + 1, 2):
        q_src(~seen_src.S, replace) << any_pair_bool(q_src @ A)
        if q_src.nvals == 0:
            raise NoPath(f"No path between {source} and {target}.")
        if any_pair_bool(q_src @ q_dst):
            return i

        seen_dst(q_dst.S) << True
        q_dst(~seen_dst.S, replace) << any_pair_bool(q_dst @ AT)
        if q_dst.nvals == 0:
            raise NoPath(f"No path between {source} and {target}.")
        if any_pair_bool(q_src @ q_dst):
            return i + 1

        seen_src(q_src.S) << True
    raise NoPath(f"No path between {source} and {target}.")


def _keys_of(G):
    """A function from an array of ids to an array of their nodes."""
    id_to_key = G.id_to_key

    def keys_of(ids):
        # `fromiter`, so that a tuple node stays one entry.
        return np.fromiter(map(id_to_key.__getitem__, ids.tolist()), dtype=object, count=len(ids))

    return keys_of


def _paths(head, index, levels, keys_of, *, toward=False):
    """Map each node a walk from `head` (id `index`) reaches to its path, a list of nodes.

    `levels` gives `(child_ids, parent_ids)` a level at a time, the children sorted. A child's
    path is its parent's and then the child, or, with `toward` (a walk along edges backwards),
    the child and then its parent's. A level of `_ARRAY_LEVEL` nodes or more is built at once
    in an array, a row per path; a smaller one a path at a time, which costs less where the
    levels are many and short, as in a grid.
    """
    paths = {head: [head]}
    prev_rows = [[head]]  # the paths of the level above, as they are in `paths`
    prev_array = None  # the same in an array, if they were built in one
    prev_ids = np.array([index])
    for child_ids, parent_ids in levels:
        keys = keys_of(child_ids)
        at = np.searchsorted(prev_ids, parent_ids)
        if len(keys) < _ARRAY_LEVEL:
            keys = keys.tolist()
            pairs = zip(at.tolist(), keys, strict=True)
            if toward:
                rows = [[key, *prev_rows[i]] for i, key in pairs]
            else:
                rows = [[*prev_rows[i], key] for i, key in pairs]
            array = None
        else:
            width = len(prev_rows[0])
            if prev_array is None:
                # `fromiter`, so that a tuple node stays one entry.
                prev_array = np.fromiter(
                    chain.from_iterable(prev_rows), dtype=object, count=len(prev_rows) * width
                ).reshape(-1, width)
            array = np.empty((len(keys), width + 1), dtype=object)
            if toward:
                array[:, 0] = keys
                array[:, 1:] = prev_array[at]
            else:
                array[:, :width] = prev_array[at]
                array[:, width] = keys
            rows = array.tolist()
            keys = keys.tolist()
        paths.update(zip(keys, rows, strict=True))
        # The ids come unsigned and the parents signed; one type spares `searchsorted` a cast.
        prev_rows, prev_array, prev_ids = rows, array, child_ids.view(np.int64)
    return paths


def single_source_shortest_path(G, source, *, depth=None):
    """A shortest path from `source` to each node at most `depth` levels away (None: any).

    A node's path is its parent's in `_bfs_parent_levels`'s tree, its neighbor on the level
    above first in node order, and then the node. The nodes come by level, each level in node
    order, and every path starts with `source` as given.
    """
    levels = _bfs_parent_levels(G, source, cutoff=depth)
    return _paths(source, G._key_to_id[source], levels, _keys_of(G))


def single_target_shortest_path(G, target, *, depth=None):
    """A shortest path to `target` from each node at most `depth` levels from it (None: any)."""
    levels = _bfs_parent_levels(G, target, cutoff=depth, transpose=True)
    return _paths(target, G._key_to_id[target], levels, _keys_of(G), toward=True)


def _batch_parent_levels(G, sources, depth):
    """`_bfs_parent_levels` from each of `sources` at once, one row of a matrix per source.

    Gives `(bounds, child_ids, parent_ids)` per level: the children of the walk from
    `sources[row]` are `child_ids[bounds[row]:bounds[row + 1]]`, sorted, with their parents.
    """
    A = _adjacency(G)
    n = A.nrows
    k = len(sources)
    rows = np.arange(k)
    q = Matrix.from_coo(rows, sources, sources, dtype=int, nrows=k, ncols=n, name="q")
    seen = _visited(Matrix.from_coo(rows, sources, True, nrows=k, ncols=n, name="seen"))
    min_first = semiring.min_first[int]
    own_index = indexunary.colindex[int]
    every_row = np.arange(k + 1, dtype=np.uint64)
    levels = []
    for _i in range(1, _get_cutoff(n, depth)):
        q(~seen.S, replace) << min_first(q @ A)
        if q.nvals == 0:
            break
        seen(q.S) << True
        row_ids, child_ids, parent_ids = q.to_coo()
        levels.append((np.searchsorted(row_ids, every_row), child_ids, parent_ids))
        q << own_index(q)
    return levels


def _row_levels(levels, row):
    for bounds, child_ids, parent_ids in levels:
        start, stop = bounds[row], bounds[row + 1]
        if start == stop:
            return
        yield child_ids[start:stop], parent_ids[start:stop]


def all_pairs_shortest_path(G, *, depth=None):
    """Yield `(node, paths)` for each node in node order, as `single_source_shortest_path`.

    The walks are made a batch of sources at a time, so that a level is one product for the
    batch; a batch holds about `_BATCH_ENTRIES` ids of the levels it reaches. A node's paths
    are built when it is yielded.
    """
    n = len(G)
    id_to_key = G.id_to_key
    names = np.fromiter(map(id_to_key.__getitem__, range(n)), dtype=object, count=n)
    per_batch = max(1, _BATCH_ENTRIES // max(n, 1))
    for start in range(0, n, per_batch):
        sources = np.arange(start, min(n, start + per_batch))
        levels = _batch_parent_levels(G, sources, depth)
        for row, index in enumerate(sources.tolist()):
            node = names[index]
            yield node, _paths(node, index, _row_levels(levels, row), names.__getitem__)


def bidirectional_shortest_path(G, source, target):
    """A shortest path from `source` to `target`, both as given, from a walk out of each.

    Each step widens the walk whose newest level is smaller. The first node one walk reaches
    that the other has reached lies on a shortest path (no node was in both before the step),
    which joins the two walks' trees there: its parent in each is its neighbor one level nearer
    that walk's start, first in node order. Raises NoPath if either walk runs out first.
    """
    src = G._key_to_id[source]
    dst = G._key_to_id[target]
    if src == dst:
        return [source]
    A = _adjacency(G)
    AT = _adjacency(G, transpose=True)
    n = A.nrows
    parents = {}  # by start: each node its walk reached, with its parent (the start, itself)
    fronts = {}  # by start: its walk's newest level, each node holding its own id
    for start in (src, dst):
        parents[start] = _visited(Vector(int, n, name="parents"))
        parents[start][start] = start
        fronts[start] = Vector(int, n, name="front")
        fronts[start][start] = start
    min_first = semiring.min_first[int]
    own_index = indexunary.index[int]
    while True:
        start, other, M = (
            (src, dst, A) if fronts[src].nvals <= fronts[dst].nvals else (dst, src, AT)
        )
        q, seen = fronts[start], parents[start]
        q(~seen.S, replace) << min_first(q @ M)
        if q.nvals == 0:
            raise NoPath(f"No path between {source} and {target}.")
        seen(q.S) << q
        met = q.ewise_mult(parents[other], binary.pair).new(name="met")
        if met.nvals:
            [middle, *_] = met.to_coo(values=False)[0].tolist()
            break
        q << own_index(q)
    ids = []
    node = middle
    while node != src:
        ids.append(node)
        node = parents[src].get(node)
    ids.reverse()
    node = middle
    while node != dst:
        node = parents[dst].get(node)
        ids.append(node)
    # `ids` runs from the node after `src` to `dst`.
    return [source, *map(G.id_to_key.__getitem__, ids[:-1]), target]


def predecessor(G, source, target=None, *, depth=None):
    """Each node's neighbors on the level above in a walk from `source` of `depth` levels.

    On a directed graph a node's predecessors are its in-neighbors. Without `target`, gives
    `(pred, seen)`: each node reached mapped to its predecessors and to its level, by level and
    then in node order, each list in node order. With `target`, its predecessors and its level,
    or `([], -1)` if the walk does not reach it; the walk stops at its level. `source` is given
    as passed wherever it appears.
    """
    index = G._key_to_id[source]
    keys_of = _keys_of(G)
    AT = _adjacency(G, transpose=True)

    def keys_with_source(ids):
        keys = keys_of(ids)
        for at in np.flatnonzero(ids == index).tolist():
            keys[at] = source  # one at a time, so that a tuple stays one entry
        return keys

    if target is not None:
        dst = G._key_to_id[target]
        reached = _bfs_level(G, source, target, cutoff=depth)
        level = reached.get(dst)
        if level is None:
            return [], -1
        # The levels of its in-neighbors that the walk reached.
        nbr_levels = reached.ewise_mult(AT[dst, :].new(name="row"), binary.first).new()
        ids = select.valueeq(nbr_levels, level - 1).new().to_coo(values=False)[0]
        return keys_with_source(ids).tolist(), level
    reached = _bfs_level(G, source, cutoff=depth)
    ids, level_of_id = reached.to_coo()
    order = np.argsort(level_of_id, kind="stable")
    ids, level_of_id = ids[order], level_of_id[order]
    # Each node's in-neighbors, a row per node reached, kept where one level up.
    rows, cols, _ = AT[ids, :].new(name="in_neighbors").to_coo(values=False)
    level_of = np.full(AT.nrows, -2, dtype=level_of_id.dtype)  # -2: not reached
    level_of[ids] = level_of_id
    above = level_of[cols] == level_of_id[rows] - 1
    bounds = np.searchsorted(rows[above], np.arange(len(ids) + 1, dtype=rows.dtype)).tolist()
    keys = keys_with_source(ids).tolist()
    preds = keys_with_source(cols[above]).tolist()
    pred = {
        key: preds[start:stop] for key, start, stop in zip(keys, bounds, bounds[1:], strict=False)
    }
    return pred, dict(zip(keys, level_of_id.tolist(), strict=True))
