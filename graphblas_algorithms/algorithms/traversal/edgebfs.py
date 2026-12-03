"""Every edge a breadth-first walk from some nodes reaches, once each, node by node."""

import numpy as np
from graphblas import Vector, binary, replace
from graphblas.semiring import any_pair

from .._bfs import _visited

__all__ = ["edge_bfs"]

# How an edge was reached: from its tail, along it, or from its head, against it.
FORWARD = 0
REVERSE = 1


def _csr(G, transpose):
    """`(indptr, columns)` of the adjacency, or of its transpose, as int64 arrays."""
    A = G.get_property("AT") if transpose else G._A
    indptr, columns, _values = A.to_csr()
    return indptr.astype(np.int64), columns.astype(np.int64)


def _walk_order(G, source_ids, *, out, back):
    """The nodes reached from `source_ids`, each once, in the order a walk takes them.

    The sources come first, as given, then each level of the walk by id. A level is the nodes
    one step from the one before along out-edges if `out`, in-edges if `back`, or either.
    """
    n = len(G)
    seen = _visited(Vector(bool, n, name="seen"))
    seen.build(source_ids, np.ones(len(source_ids), bool))
    frontier = seen.dup(name="frontier")
    steps = []
    if out:
        steps.append(G.get_property("offdiag"))
    if back:
        steps.append(G.get_property("AT"))
    reached = Vector(bool, n, name="reached")
    order = [source_ids]
    any_pair_bool = any_pair[bool]
    while True:
        reached(~seen.S, replace) << any_pair_bool(frontier @ steps[0])
        for A in steps[1:]:
            reached(binary.any, mask=~seen.S) << any_pair_bool(frontier @ A)
        if reached.nvals == 0:
            return np.concatenate(order)
        seen(reached.S) << True
        order.append(reached.to_coo(values=False)[0].astype(np.int64))
        frontier, reached = reached, frontier


def _rows(indptr, columns, nodes):
    """The entries of the rows `nodes`, in that order: `(rows, columns)`."""
    counts = indptr[nodes + 1] - indptr[nodes]
    starts = np.repeat(indptr[nodes] - (np.cumsum(counts) - counts), counts)
    return np.repeat(nodes, counts), columns[np.arange(len(starts)) + starts]


def edge_bfs(G, source_ids, *, reverse=False, ignore=False):
    """`(tails, heads, how)`: the edges NetworkX's `edge_bfs` yields, as ids, in a BFS order.

    `source_ids` are unique ids, in the order given; None for every node, in node order. Each
    node reached gives its edges once each: a directed graph its out-edges, its in-edges if
    `reverse`, or both if `ignore`, each edge where it is first met, and `how` says whether
    from its tail (FORWARD) or its head (REVERSE); an undirected graph each edge from the end
    met first. A node's edges come by the id of the other end, its out-edges before its
    in-edges.
    """
    directed = G.is_directed()
    if source_ids is None:
        order = np.fromiter(G._key_to_id.values(), np.int64, len(G))
    else:
        order = _walk_order(
            G, source_ids, out=not (directed and reverse), back=directed and (reverse or ignore)
        )
    position = np.full(len(G), -1, np.int64)
    position[order] = np.arange(len(order))
    if directed and reverse:
        heads, tails = _rows(*_csr(G, True), order)
        return tails, heads, np.full(len(tails), REVERSE, np.int8)
    tails, heads = _rows(*_csr(G, False), order)
    if not directed:
        # Each edge is in the rows of both its ends: it is met first at the end first reached.
        first = position[tails] <= position[heads]
        tails, heads = tails[first], heads[first]
        return tails, heads, np.full(len(tails), FORWARD, np.int8)
    if not ignore:
        return tails, heads, np.full(len(tails), FORWARD, np.int8)
    # Each edge is met as an out-edge of its tail and an in-edge of its head; a node gives its
    # out-edges first, so a self-loop is met along it.
    in_heads, in_tails = _rows(*_csr(G, True), order)
    along = position[tails] <= position[heads]
    against = position[in_heads] < position[in_tails]
    tails, heads = tails[along], heads[along]
    in_tails, in_heads = in_tails[against], in_heads[against]
    # Interleave by the node met, its out-edges first; each part is already in that order.
    key = np.concatenate([2 * position[tails], 2 * position[in_heads] + 1])
    at = np.argsort(key, kind="stable")
    how = np.concatenate(
        [np.full(len(tails), FORWARD, np.int8), np.full(len(in_tails), REVERSE, np.int8)]
    )
    return (
        np.concatenate([tails, in_tails])[at],
        np.concatenate([heads, in_heads])[at],
        how[at],
    )
