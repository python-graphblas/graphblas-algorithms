import math

import numpy as np
from graphblas import Matrix, Vector, binary, monoid, replace, unary
from graphblas.semiring import any_first, any_pair, any_second, min_plus

__all__ = ["local_bridges"]

# The memory a batch of span rows may take, and the bytes a row may take per node of the graph
# at a batch's peak. Measured on 20000 nodes (a random tree, where a row searches a whole side,
# and random bipartite graphs, whose frontiers are wide): up to about 9 bytes for the
# breadth-first rows and 45 for the Bellman-Ford rows, with rows reaching half the nodes.
# A row can reach all of them, so these are those figures doubled or more.
_BATCH_BUDGET = 2**30
_HOP_BYTES = 32
_WEIGHTED_BYTES = 96


def _batch_rows(n, bytes_per_node):
    """How many span rows a batch holds on `n` nodes."""
    return max(1, _BATCH_BUDGET // (bytes_per_node * n))


def local_bridge_ids(G):
    """The ids `(u, v)` of the edges whose ends share no neighbor, with `u < v`, sorted.

    A self-loop makes a node its own neighbor, so no edge at a node with a self-loop is a
    local bridge, nor is a self-loop itself, as where NetworkX intersects neighbor sets.
    """
    U = G.get_property("U-")
    if U.nvals == 0:
        empty = np.empty(0, np.uint64)
        return empty, empty
    A = G._A
    shared = any_pair[bool](A @ A).new(mask=U.S)
    bridges = U.dup(mask=~shared.S)
    rows, columns, _ = bridges.to_coo(values=False)
    order = np.lexsort((columns, rows))
    return rows[order], columns[order]


def _start(A, sources, targets):
    """Each source's neighbors but its target, a row per source; and the sources and targets.

    Walking on from these rows, with each row's source taken as reached at 0, never crosses
    the edge from the source to its target: the source is left only through these neighbors.
    """
    b = len(sources)
    rows = np.arange(b, dtype=np.uint64)
    T = Matrix.from_coo(rows, targets, True, nrows=b, ncols=A.ncols)
    S = Matrix.from_coo(rows, sources, True, nrows=b, ncols=A.ncols)
    return A[sources, :].new(mask=~T.S), S, T


def _prefer_bitmap(M):
    """Hold `M` as a bitmap once more than 1% of it is filled, rather than sparse.

    The rows filled so far grow as a search goes, a whole side of the graph on a tree. Held
    sparse, each update made a new copy, and a batch's peak ran to hundreds of bytes an entry;
    a bitmap, a byte or so a row and node, is updated in place. Below 1% a row's few entries
    stay sparse, so a batch of short searches does not pay for a whole bitmap.
    """
    M.ss.config["bitmap_switch"] = 0.01


def _hop_spans(G, sources, targets):
    """The fewest edges from each source to its target without the edge between them.

    A breadth-first search a row per pair; a row stops at its target. `inf` where the target
    is not reached.
    """
    A = G._A
    b = len(sources)
    F, S, T = _start(A, sources, targets)
    F = unary.one[bool](F).new()
    seen = binary.lor(F | S).new()
    _prefer_bitmap(F)
    _prefer_bitmap(seen)
    spans = np.full(b, -1, np.int64)
    active = np.ones(b, bool)
    depth = 1
    while F.nvals > 0:
        depth += 1
        F(~seen.S, replace) << any_pair[bool](F @ A)
        reached = F.dup(mask=T.S)
        if reached.nvals > 0:
            rows, _, _ = reached.to_coo(values=False)
            spans[rows] = depth
            active[rows] = False
            keep = Vector.from_coo(np.flatnonzero(active), True, size=b)
            F << any_second[bool](keep.diag() @ F)
        seen(F.S) << True
    return [span if span >= 0 else math.inf for span in spans.tolist()]


def _weighted_spans(G, sources, targets):
    """The least sum of weights from each source to its target without the edge between them.

    Bellman-Ford a row per pair. A row walks on only from lengths that changed and that are
    below its target's length so far, which no longer path can lower as weights are at least 0.
    `inf` where the target is not reached.
    """
    A = G._A
    dtype = A.dtype
    b = len(sources)
    F, S, T = _start(A, sources, targets)
    D = F.dup()
    D(S.S) << 0
    Mask = Matrix(bool, b, A.ncols)
    for M in [F, D, Mask]:
        _prefer_bitmap(M)
    one = unary.one[bool]
    while F.nvals > 0:
        F << min_plus[dtype](F @ A)
        Mask << one(F)
        Mask(binary.second) << binary.lt(F & D)
        F(Mask.V, replace) << F
        D(F.S) << F
        bound = D.dup(mask=T.S).reduce_rowwise(monoid.min).new()
        if bound.nvals > 0 and F.nvals > 0:
            Mask << one(F)
            Mask(binary.second) << binary.lt(F & any_first[dtype](bound.diag() @ F))
            F(Mask.V, replace) << F
    lengths = D.dup(mask=T.S).reduce_rowwise(monoid.min).new()
    ids, values = lengths.to_coo()
    spans = [math.inf] * b
    for i, value in zip(ids.tolist(), values.tolist(), strict=True):
        spans[i] = value
    return spans


def _unit_weights(G):
    """Whether every edge but a self-loop weighs the integer 1, so a span is a hop count."""
    if G._A.dtype.np_type.kind not in "iu":
        return False
    least, greatest = G.get_properties("min_element- max_element-")
    return least.get(0) == 1 and greatest.get(0) == 1


def local_bridges(G, *, with_span=True, weighted=False):
    """Yield `(u, v)`, or `(u, v, span)`, for each edge whose ends share no neighbor.

    `u` is the end first in node order, as in NetworkX's `G.edges`; edges come by `u` and then
    by `v`, both in node order. A span is the least length from `u` to `v` without their edge:
    the fewest edges, or with `weighted` the least sum of `G`'s values, which must be at least
    0 and, if integers, small enough that no length reaches 2**63. `inf` where there is none.
    Spans are computed a batch of edges at a time, as they are read.
    """
    id_to_key = G.id_to_key
    rows, columns = local_bridge_ids(G)
    if not with_span:
        for u, v in zip(rows.tolist(), columns.tolist(), strict=True):
            yield id_to_key[u], id_to_key[v]
        return
    if len(rows) == 0:
        return
    if weighted and not _unit_weights(G):
        spans_of, size = _weighted_spans, _batch_rows(len(G), _WEIGHTED_BYTES)
    else:
        spans_of, size = _hop_spans, _batch_rows(len(G), _HOP_BYTES)
    for start in range(0, len(rows), size):
        sources = rows[start : start + size]
        targets = columns[start : start + size]
        spans = spans_of(G, sources, targets)
        for u, v, span in zip(sources.tolist(), targets.tolist(), spans, strict=True):
            yield id_to_key[u], id_to_key[v], span
