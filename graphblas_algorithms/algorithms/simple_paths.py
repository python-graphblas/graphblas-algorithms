import math

import numpy as np
from graphblas import Matrix, Vector, binary

from ._bfs import walk
from ._helpers import as_graph

__all__ = ["all_simple_paths", "is_simple_path"]

# After this many steps, and one more for so many edges, a search finds how far each node is from a
# target, which takes about as long, and from then on leaves out what is too far away. It does so
# again each time that it has taken this many without a path, now for the nodes not on its path.
_FIRST_STEPS = 256
_EDGES_FOR_A_STEP = 512


def is_simple_path(G, nodes):
    """Whether `nodes`, a list of labels, is a path that visits no node twice.

    Each node needs an edge to the next. One node of the graph is a path; an empty list is not.
    """
    G = as_graph(G)
    if len(nodes) == 0:
        return False
    if len(nodes) == 1:
        return nodes[0] in G
    A = G._A  # offdiag instead?
    if A.nvals < len(nodes) - 1:
        return False
    key_to_id = G._key_to_id
    indices = [key_to_id[key] for key in nodes if key in key_to_id]
    if len(indices) != len(nodes) or len(indices) > len(set(indices)):
        return False
    # Check all steps in path at once
    P = Matrix.from_coo(indices[:-1], indices[1:], True, nrows=A.nrows, ncols=A.ncols)
    P << binary.second(A & P)
    return P.nvals == len(indices) - 1
    # Alternative
    # it = iter(indices)
    # prev = next(it)
    # for cur in it:
    #     if (prev, cur) not in A:
    #         return False
    #     prev = cur
    # return True


def all_simple_paths(G, source, targets, *, cutoff=None):
    """Yield each path from `source` to one of `targets` that visits no node twice.

    A path is a list of labels. It can go through one target to another, and is `[source]` alone
    if `source` is a target. There can be very many: in a complete graph of 12 nodes, 10 million
    between any two. But they come one by one, and how long the next one takes depends on the size
    of the graph, not on the number of ways into its dead ends.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Weights are not read.
    source : label
    targets : list of labels or Vector
    cutoff : number, optional
        The most edges a path may have.

    Examples
    --------
    `targets` is a list, also if it is only one:

    >>> import graphblas_algorithms as ga
    >>> roads = ga.Graph.from_edges(["home", "home", "park"], ["lake", "park", "lake"])
    >>> sorted(ga.all_simple_paths(roads, "home", ["lake"]))
    [['home', 'lake'], ['home', 'park', 'lake']]
    """
    G = as_graph(G)
    n = len(G)
    source = G._key_to_id[source]
    targets = set(G.list_to_ids(targets).tolist())
    # Any simple path is short enough for some cutoffs. Then it only matters which nodes have a way.
    is_limited = cutoff is not None and cutoff < n - 1
    cutoff = math.ceil(cutoff) if is_limited else n - 1
    adj = G._adj
    starts, cols = memoryview(adj._indptr), memoryview(adj._cols)
    label = G.id_to_key.__getitem__

    # Each node is at least so far from a target by nodes off the path. `n` is never, and a node on
    # the path has `n + 1`.
    away_from_start = np.zeros(n, np.int64)  # with no node on the path
    away = memoryview(away_from_start.copy())
    path, labels, rows = [], [], []
    room = cutoff  # how many edges the path may still get
    left = len(targets)  # how many targets are not on it
    steps = 0
    since = 0  # the step of the last path, or inf if the next one is near
    into = None  # the edges into each node, once there are dead ends to learn from
    patience = _FIRST_STEPS + len(cols) // _EDGES_FOR_A_STEP
    row = iter([source])
    while True:
        for node in row:
            if away[node] > room:
                continue
            is_target = node in targets
            if is_target:
                yield [*labels, label(node)]
                since = steps
            if room > 0 and left > is_target:
                break
        else:
            if not path:
                return
            node = path.pop()
            labels.pop()
            left += node in targets
            room += is_limited
            row = rows.pop()
            if into is None:
                away[node] = away_from_start[node]
                continue
            around = cols[starts[node] : starts[node + 1]].tolist()
            if not _free(node, around, node in targets, away, is_limited, patience, *into):
                # Many dead ends are none any more. It takes less time to learn the others again.
                away = memoryview(_off(path, away_from_start))
                since = steps
            continue
        rows.append(row)
        around = cols[starts[node] : starts[node + 1]].tolist()
        if into is not None:
            around.sort(key=away.__getitem__)
        row = iter(around)
        path.append(node)
        labels.append(label(node))
        away[node] = n + 1
        left -= is_target
        room -= is_limited
        steps += 1
        if steps == patience:
            away_from_start = _away(G, targets, [], cutoff)
            away = memoryview(_off(path, away_from_start))
        if steps - since >= patience:
            # Now `away` is exact, and `_free` keeps it so while the path gets shorter. When a node
            # with a way to a target is next, the nearest ones from there lead straight to it.
            away = memoryview(_away(G, targets, path, cutoff))
            since = math.inf  # so not again before that path
            if into is None:
                adj = G._pred if G.is_directed() else adj
                into = memoryview(adj._indptr), memoryview(adj._cols)


def _off(path, away):
    """A copy of the array `away`, for a search that has the nodes of `path` on its path."""
    away = away.copy()
    away[path] = len(away) + 1
    return away


def _away(G, targets, path, cutoff):
    """How many edges each node is from a target if it cannot go through the nodes of `path`."""
    n = len(G)
    level = Vector(int, n)
    if path:
        level[path] = -1  # as if the walk had been there
    level[sorted(targets.difference(path))] = 0  # some: no path goes on from the last
    level, _ = walk(G, None, direction="in", max_level=cutoff, resume=(level, None))
    return _off(path, level.to_dense(fill_value=n))


def _free(node, around, is_target, away, is_limited, most, starts, cols):
    """Set `away` of a `node` that leaves the path, from that of the nodes `around` it.

    So a search does not go twice into a dead end for the same path. This is the idea of Johnson's
    search for cycles, with distances in place of blocked nodes, to hold with a cutoff too.

    `away` must never be more than one step above that of any node around. So nodes that `node` has
    cut off while it was on the path come nearer again. Unless the search `is_limited`, only those
    that are `n` away do. Others can then seem too far, but less than `n`, so no path is lost.
    `starts` and `cols` have the edges into each node.

    Returns False, with `away` of no more use, if more than `most` nodes come nearer.
    """
    n = len(away)
    nearest = -1 if is_target else min(map(away.__getitem__, around), default=n)
    if nearest >= n:
        away[node] = n
        return True
    away[node] = min(nearest + 1, n - 1)
    nearer = [node]
    for other in nearer:  # which grows
        if len(nearer) > most:
            return False
        distance = min(away[other] + 1, n - 1)
        limit = distance if is_limited else n - 1
        for one in cols[starts[other] : starts[other + 1]].tolist():
            if limit < away[one] <= n:
                away[one] = distance
                nearer.append(one)
    return True
