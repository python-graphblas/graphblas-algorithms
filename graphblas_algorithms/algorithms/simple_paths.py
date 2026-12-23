import math

import numpy as np
from graphblas import Matrix, binary

from ._bfs import walk
from ._helpers import as_graph

__all__ = ["all_simple_paths", "is_simple_path"]

# After this many steps, and one more for so many edges, a search finds how far each node is from a
# target, which takes about as long, and from then on leaves out what is too far away.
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
    between any two.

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
    cutoff = n - 1 if cutoff is None else math.ceil(min(cutoff, n - 1))
    adj = G._adj
    starts, cols = memoryview(adj._indptr), memoryview(adj._cols)
    label = G.id_to_key.__getitem__

    # At least how far each node is from a target, but `n` for those on the path
    away = memoryview(np.zeros(n, np.int64))
    path, labels, rows, was_away = [], [], [], []
    room = cutoff  # how many edges the path may still get
    left = len(targets)  # how many targets are not on it
    steps = 0
    patience = _FIRST_STEPS + len(cols) // _EDGES_FOR_A_STEP
    row = iter([source])
    while True:
        for node in row:
            if away[node] > room:
                continue
            is_target = node in targets
            if is_target:
                yield [*labels, label(node)]
            if room > 0 and left > is_target:
                break
        else:
            if not path:
                return
            node = path.pop()
            labels.pop()
            away[node] = was_away.pop()
            left += node in targets
            room += 1
            row = rows.pop()
            continue
        rows.append(row)
        row = iter(cols[starts[node] : starts[node + 1]].tolist())
        path.append(node)
        labels.append(label(node))
        was_away.append(away[node])
        away[node] = n
        left -= is_target
        room -= 1
        steps += 1
        if steps == patience:
            level, _ = walk(G, sorted(targets), direction="in", max_level=cutoff)
            level = np.array(level.to_dense(fill_value=n))  # ours to change
            was_away = level[path].tolist()
            level[path] = n
            away = memoryview(level)
