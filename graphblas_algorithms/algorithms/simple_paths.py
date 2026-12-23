import math
from collections import defaultdict

import numpy as np
from graphblas import Matrix, binary

from ._bfs import walk
from ._helpers import as_graph

__all__ = ["all_simple_paths", "is_simple_path"]

# After this many steps, and one more for so many edges, a search finds how far each node is from a
# target, which takes about as long, and from then on leaves out what is too far away. After this
# many without a path it learns from dead ends too. That doubles the time of a step.
_FIRST_STEPS = 256
_EDGES_FOR_A_STEP = 512


def is_simple_path(G, nodes):
    """Whether `nodes`, a list of labels, is a path that visits no node twice.

    Each node needs an edge to the next. One node of the graph is a path; an empty list is not.
    """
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
    between any two. But they come one by one, and the time to the next one does not grow with the
    number of ways into dead ends. At worst it grows with the number of nodes times that of edges.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Weights are not read.
    source : label
    targets : list of labels
    cutoff : number, optional
        The most edges a path may have.
    """
    G = as_graph(G, values=False)
    n = len(G)
    source = G._key_to_id[source]
    targets = set(G.list_to_ids(targets).tolist())
    cutoff = n - 1 if cutoff is None else math.ceil(min(cutoff, n - 1))
    adj = G._adj
    starts, cols = memoryview(adj._indptr), memoryview(adj._cols)
    label = G.id_to_key.__getitem__

    # Each node is at least so far from a target by nodes off the path. `n` is never, and a node on
    # the path has `n + 1`.
    away = memoryview(np.zeros(n, np.int64))
    path, labels, rows, was_away = [], [], [], []
    room = cutoff  # how many edges the path may still get
    left = len(targets)  # how many targets are not on it
    steps = 0
    steps_at_path = 0  # when the last one was found
    learns = False
    learned, behind = set(), defaultdict(list)  # for `_learn`
    patience = _FIRST_STEPS + len(cols) // _EDGES_FOR_A_STEP
    row = iter([source])
    while True:
        for node in row:
            if away[node] > room:
                continue
            is_target = node in targets
            if is_target:
                yield [*labels, label(node)]
                steps_at_path = steps
            if room > 0 and left > is_target:
                break
        else:
            if not path:
                return
            node = path.pop()
            labels.pop()
            before = was_away.pop()
            if learns:
                around = cols[starts[node] : starts[node + 1]].tolist()
                _learn(node, around, node in targets, away, learned, behind)
            else:
                away[node] = before
            left += node in targets
            room += 1
            row = rows.pop()
            continue
        rows.append(row)
        row = iter(cols[starts[node] : starts[node + 1]].tolist())
        path.append(node)
        labels.append(label(node))
        was_away.append(away[node])
        away[node] = n + 1
        left -= is_target
        room -= 1
        steps += 1
        if steps - steps_at_path > _FIRST_STEPS:
            learns = True
        if steps == patience:
            level, _ = walk(G, sorted(targets), direction="in", max_level=cutoff)
            level = np.array(level.to_dense(fill_value=n))  # ours to change
            was_away = level[path].tolist()
            level[path] = n + 1
            away = memoryview(level)


def _learn(node, around, is_target, away, learned, behind):
    """Set `away` of a `node` that leaves the path, from that of the nodes `around` it.

    So a search does not go twice into a dead end for the same path. This is the idea of Johnson's
    search for cycles, with distances in place of blocked nodes, to hold with a cutoff too.

    `away` must never be more than one step above that of any node around. So nodes that `node` has
    cut off while it was on the path come nearer again. Only a node that has been here can be too
    far: those are `learned`, and `behind[other]` lists the ones that `other` is around.
    """
    n = len(away)
    away[node] = 0 if is_target else min(n, 1 + min(map(away.__getitem__, around), default=n))
    if node not in learned:
        learned.add(node)
        for other in around:
            behind[other].append(node)
    nearer = [node]
    for other in nearer:  # which grows
        distance = away[other] + 1
        for one in behind.get(other, ()):
            if distance < away[one] <= n:
                away[one] = distance
                nearer.append(one)
