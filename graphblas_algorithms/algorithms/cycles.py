import math

import numpy as np
from graphblas import Matrix, binary, dtypes, monoid, select
from graphblas.semiring import plus_pair

from ._bfs import walk
from ._helpers import as_graph, as_undirected_graph
from .cluster import total_triangles
from .components import _labels
from .traversal.depth_first_search import _walk_all

__all__ = ["find_cycle", "girth"]

# Entries that one level of a block of walks should hold, at about 16 bytes each.
_BUDGET = 2**24


def _shortest_cycle(A, start, stop, depth, best):
    """The shortest cycle found by walking `depth` levels from each of the nodes `start:stop`.

    A walk at level `d` closes a cycle of length `2 * d + 1` at an edge within the level, and one of
    `2 * d + 2` at a node with two neighbors in the level. The walk may join the cycle by a path, so
    the true cycle can be shorter, but a walk from a node of a shortest cycle finds its length.

    Returns the length, or `best` if none is shorter, and the entries per walk in the largest level.
    The length is None if a level is far over the budget.
    """
    size = stop - start
    nodes = np.arange(start, stop)
    seen = Matrix.from_coo(nodes - start, nodes, True, nrows=size, ncols=A.nrows)
    level = A[start:stop, :].new()
    peak = max(1, level.nvals)
    d = 1
    while d <= depth and 2 * d + 1 < best and level.nvals:
        # How many neighbors in this level each node of this level and the next has
        neighbors = plus_pair[dtypes.INT64](level @ A).new(mask=~seen.S)
        peak = max(peak, neighbors.nvals)
        if size > 1 and peak > 4 * _BUDGET:
            return None, peak / size
        if binary.pair(neighbors & level).new().nvals:
            return 2 * d + 1, peak / size
        # No edge is within the level, so `neighbors` is the next level
        if neighbors.reduce_scalar(monoid.max).get(0) > 1:
            return min(best, 2 * d + 2), peak / size
        seen(level.S) << True
        level = neighbors
        d += 1
    return best, peak / size


def girth(G):
    """The length of a shortest cycle in an undirected graph, or `math.inf` if it has none.

    A self-loop is a cycle of length 1.
    """
    G = as_undirected_graph(G, values=False)
    if G.get_property("has_self_edges"):
        return 1
    A = G._A
    n = A.nrows
    if A.nvals // 2 == n - _labels.count_roots(_labels.component_labels(A)):
        return math.inf  # a forest
    # Two steps from a node reach the sum of its neighbors' degrees
    degrees = G.get_property("degrees+")
    per_walk = (degrees @ degrees).get(0) / n
    depth = 1  # Walk deeper from every node only when no walk so far finds a cycle
    best = math.inf
    while best == math.inf:
        start = 0
        while start < n:
            size = min(n - start, max(1, int(_BUDGET / per_walk)))
            length, per_walk = _shortest_cycle(
                A, start, start + size, n if size == n else depth, best
            )
            if length is None:
                continue  # with smaller blocks
            if length <= 4:
                return 3 if length == 3 or total_triangles(G) > 0 else 4
            best = length
            start += size
        depth *= 2
    return best


def find_cycle(G, sources=None, *, direction="out"):
    """The nodes of a cycle, or an empty list if there is none.

    They are a list of labels, each node joined to the next and the last to the first. A self-loop
    is a cycle of one node. If there are several cycles this is any of them, not the shortest.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Weights are not read.
    sources : list, optional
        Labels of nodes. Only what can be reached from them is searched. By default it is all.
    direction : {"out", "in", "both"}
        Which edges of a directed graph lead on: those out of a node, those into it, or both. With
        "both", the edges both ways between two nodes are a cycle.
    """
    if direction not in {"out", "in", "both"}:
        raise ValueError(f'direction must be "out", "in" or "both"; got {direction!r}')
    G = as_graph(G, values=False)
    ids = np.arange(len(G)) if sources is None else G.list_to_ids(sources).astype(np.int64)
    if not G.is_directed() or direction == "both":
        cycle = _cycle_off_a_tree(G, ids)
    else:
        level = np.zeros(len(G), np.int64)
        if sources is not None:
            level = walk(G, ids, direction=direction)[0].to_dense(-1)
        cycle = _cycle_in_a_strong_component(G._A, level, direction)
    return G.list_to_keys(cycle)


def _cycle_off_a_tree(G, ids):
    """The ids of a cycle that `ids` lead to if the direction of the edges is ignored.

    An edge that is not in a depth-first tree joins a node to one above it.
    """
    U = G.to_undirected() if G.is_directed() else G
    nodes, parents = _walk_all(U, ids)
    place = np.full(len(G), -1)
    place[nodes] = np.arange(len(nodes))
    parent = np.full(len(G), -1)
    parent[nodes] = parents
    if G.is_directed():
        there_and_back = select.triu(binary.pair(G._A & G.get_property("AT")).new(), 1)
        tails, heads, _ = there_and_back.new().to_coo(values=False)
        found = np.flatnonzero(place[tails] >= 0)
        if len(found) > 0:
            return [int(tails[found[0]]), int(heads[found[0]])]
    tails, heads, _ = U._A.to_coo(values=False)
    closes = (tails == heads) | ((place[tails] > place[heads]) & (parent[tails] != heads))
    found = np.flatnonzero(closes & (place[tails] >= 0))
    if len(found) == 0:
        return []
    node, top = int(tails[found[0]]), int(heads[found[0]])
    cycle = [node]
    while node != top:
        node = int(parent[node])
        cycle.append(node)
    return cycle[::-1]  # down the tree, as a search finds it


def _cycle_in_a_strong_component(A, level, direction):
    """The ids of a cycle near the sources, where `level` is each node's distance from them.

    It is -1 for a node they do not reach. A node of a strong component has an edge to another node
    of it, or to itself if it has a self-loop. So following such edges comes back to a node.
    """
    labels = _labels.strong_component_labels(A)
    tails, heads, _ = A.to_coo(values=False)
    inside = (labels[tails] == labels[heads]) & (level[tails] >= 0)
    tails, heads = tails[inside], heads[inside]
    if len(tails) == 0:
        return []
    if direction == "in":
        tails, heads = heads, tails
    after = np.empty(A.nrows, np.int64)
    after[tails] = heads
    node = int(tails[level[tails] == level[tails].min()].min())
    path = {}  # in the order of the walk
    while node not in path:
        path[node] = len(path)
        node = int(after[node])
    return list(path)[path[node] :]
