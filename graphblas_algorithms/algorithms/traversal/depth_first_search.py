"""Depth-first search. Each step depends on the one before, so SciPy or Python takes them."""

from collections import defaultdict
from math import inf

import numpy as np
from scipy.sparse.csgraph import depth_first_order

from .._helpers import as_graph
from ..components._labels import scipy_graph
from .breadth_first_search import _tree_graph

__all__ = [
    "dfs_edges",
    "dfs_labeled_edges",
    "dfs_postorder_nodes",
    "dfs_predecessors",
    "dfs_preorder_nodes",
    "dfs_successors",
    "dfs_tree",
]

# SciPy reads a row again from its start each time the walk returns to the node
_LONGEST_ROW = 64


def _walk_all(G, roots):
    """`(nodes, parents)`: ids in the order of a walk from `roots`, and where it reached each from.

    A root that no other root leads to is its own parent. Neighbors are visited in node order.

    A row longer than `_LONGEST_ROW` is cut into pieces, or a node with many children would take
    quadratic time. Each piece ends with a link to the next, a node of its own, so the walk goes on
    there when the piece is done. The roots are the row of one more node, where the walk starts.
    """
    n = len(G)
    indptr, indices, _ = G._A.to_csr()
    starts = np.append(indptr.astype(np.int64), len(indices) + len(roots))
    indices = np.append(indices.astype(np.int64), roots)
    n_more = np.maximum(np.diff(starts) - 1, 0) // _LONGEST_ROW
    first = np.arange(n + 1) + np.cumsum(n_more) - n_more  # each node's first piece
    owner = np.repeat(np.arange(n + 1), n_more + 1)
    nth = np.arange(len(owner)) - first[owner]
    starts = starts[owner] + _LONGEST_ROW * nth
    linked = np.flatnonzero(nth)
    indices = np.insert(first[indices], starts[linked], linked)
    starts = np.append(starts + np.cumsum(nth > 0), len(indices))

    order, came_from = depth_first_order(scipy_graph(starts, indices), first[n])
    order = order[(nth[order] == 0) & (order != first[n])]
    nodes, parents = owner[order], owner[came_from[order]]
    return nodes, np.where(parents == n, nodes, parents)


def _walk_by_step(G, source, depth_limit, sort_neighbors):
    """Yield what `dfs_labeled_edges` does, with ids for nodes."""
    indptr, indices, _ = G._A.to_csr()
    indptr = indptr.tolist()
    keys = G.keys_by_id()
    key_to_id = G._key_to_id

    def neighbors(node):
        row = indices[indptr[node] : indptr[node + 1]]
        if sort_neighbors is None:
            return iter(row.tolist())
        return (key_to_id[key] for key in sort_neighbors(iter(keys[row].tolist())))

    if depth_limit is None:
        depth_limit = inf
    seen = bytearray(len(G))
    for root in range(len(G)) if source is None else [G._key_to_id[source]]:
        if seen[root]:
            continue
        seen[root] = True
        yield root, root, "forward"
        path = [(root, neighbors(root))] if depth_limit > 0 else []
        while path:
            node, rest = path[-1]
            for child in rest:
                if seen[child]:
                    yield node, child, "nontree"
                    continue
                seen[child] = True
                yield node, child, "forward"
                if len(path) < depth_limit:
                    path.append((child, neighbors(child)))
                    break
                yield node, child, "reverse-depth_limit"
            else:
                path.pop()
                if path:
                    yield path[-1][0], node, "reverse"
        yield root, root, "reverse"


def _tree(G, source, depth_limit, sort_neighbors):
    """`(nodes, parents)` as `_walk_all` gives them, for the arguments of the public functions."""
    if depth_limit is None and sort_neighbors is None:
        return _walk_all(G, np.arange(len(G)) if source is None else [G._key_to_id[source]])
    steps = _walk_by_step(G, source, depth_limit, sort_neighbors)
    edges = [(node, child) for node, child, label in steps if label == "forward"]
    parents, nodes = np.array(edges, np.int64).reshape(-1, 2).T
    return nodes, parents


def dfs_edges(G, source=None, *, depth_limit=None, sort_neighbors=None):
    """Yield the edges of a depth-first tree from `source`, in the order that a search takes them.

    A depth-first search goes on from the node it reached last for as long as it can, and then goes
    back. Without a `source` it starts again at the first node not reached yet, until every node is.

    Edges are pairs of labels. Of a node's neighbors the search takes the first in node order, or
    with `sort_neighbors`, a function that takes a node's neighbors and returns them in the order to
    visit them, the first of those. It goes no further than `depth_limit` edges from where it
    started, so it can miss a node that a shorter path leads to. It is many times slower with either
    of these arguments.
    """
    G = as_graph(G)
    nodes, parents = _tree(G, source, depth_limit, sort_neighbors)
    keys = G.keys_by_id()
    reached = nodes != parents
    yield from zip(keys[parents[reached]].tolist(), keys[nodes[reached]].tolist(), strict=True)


def dfs_tree(G, source=None, *, depth_limit=None, sort_neighbors=None):
    """The tree of `dfs_edges`, or a tree for each start, as a DiGraph with nodes in that order.

    Row `i` of its matrix is node `list(result)[i]`, not row `i` of `G`.
    """
    G = as_graph(G)
    return _tree_graph(G, *_tree(G, source, depth_limit, sort_neighbors))


def dfs_predecessors(G, source=None, *, depth_limit=None, sort_neighbors=None):
    """A dict from each node that `dfs_edges` reaches to the node it is reached from."""
    G = as_graph(G)
    edges = dfs_edges(G, source, depth_limit=depth_limit, sort_neighbors=sort_neighbors)
    return {child: node for node, child in edges}


def dfs_successors(G, source=None, *, depth_limit=None, sort_neighbors=None):
    """A dict from each node that `dfs_edges` goes on from to a list of the nodes it reaches."""
    G = as_graph(G)
    rv = defaultdict(list)
    for node, child in dfs_edges(G, source, depth_limit=depth_limit, sort_neighbors=sort_neighbors):
        rv[node].append(child)
    return dict(rv)


def dfs_preorder_nodes(G, source=None, *, depth_limit=None, sort_neighbors=None):
    """Yield the nodes in the order that the search of `dfs_edges` reaches them, starts included."""
    G = as_graph(G)
    nodes, _ = _tree(G, source, depth_limit, sort_neighbors)
    yield from G.keys_by_id()[nodes].tolist()


def dfs_postorder_nodes(G, source=None, *, depth_limit=None, sort_neighbors=None):
    """Yield the nodes in the order that the search of `dfs_edges` is done with them.

    That is after all that it reaches from them. In a directed graph without cycles, it is a
    topological order backward. Nodes at the `depth_limit` are left out, as in NetworkX.
    """
    G = as_graph(G)
    if depth_limit is not None or sort_neighbors is not None:
        for _, node, label in dfs_labeled_edges(
            G, source, depth_limit=depth_limit, sort_neighbors=sort_neighbors
        ):
            if label == "reverse":
                yield node
        return
    nodes, parents = _tree(G, source, depth_limit, sort_neighbors)
    names = G.keys_by_id().tolist()
    path = []
    for node, parent in zip(nodes.tolist(), parents.tolist(), strict=True):
        while path and path[-1] != parent:
            yield names[path.pop()]
        path.append(node)
    while path:
        yield names[path.pop()]


def dfs_labeled_edges(G, source=None, *, depth_limit=None, sort_neighbors=None):
    """Yield `(node, neighbor, label)` for each step of the search of `dfs_edges`.

    The label is "forward" for a step to a new node, "nontree" for an edge to a node reached before,
    and "reverse" for the step back over a "forward" edge once the search is done with `neighbor`,
    or "reverse-depth_limit" if it did not go on from there. An undirected edge has a step from each
    end. A start has a "forward" and a "reverse" step from itself to itself.
    """
    G = as_graph(G)
    names = G.keys_by_id().tolist()
    for node, neighbor, label in _walk_by_step(G, source, depth_limit, sort_neighbors):
        yield names[node], names[neighbor], label
