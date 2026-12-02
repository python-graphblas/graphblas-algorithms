import numpy as np
from graphblas import Matrix, Vector, agg, binary, replace, select, unary
from graphblas.semiring import any_pair

from ._bfs import _bfs_plain, _visited
from .components._labels import component_labels

__all__ = ["ancestors", "descendants", "is_acyclic", "transitive_closure", "transitive_reduction"]


def descendants(G, source):
    rv = _bfs_plain(G, source, name="descendants")
    index = G._key_to_id[source]
    del rv[index]
    return rv


def ancestors(G, source):
    rv = _bfs_plain(G, source, transpose=True, name="ancestors")
    index = G._key_to_id[source]
    del rv[index]
    return rv


def is_acyclic(G):
    """Whether this directed graph has no cycle; a self-loop is a cycle.

    Kahn's algorithm a round at a time: peel every node with no surviving predecessor, and
    whatever survives when nothing can be peeled is on a cycle. One vector-matrix product per
    round, as many rounds as the longest path, so the answer is cached on the graph.
    """
    cache = G._cache
    if (cached := cache.get("is_acyclic")) is not None:
        return cached
    A = G._A
    alive = Vector(bool, size=A.nrows, name="alive")
    alive << True
    while alive.nvals > 0:
        # In-degree counted over surviving predecessors only. A surviving node missing from
        # this result has none left, so it is the next to peel.
        indegrees = any_pair[bool](alive @ A).new(mask=alive.S, name="indegrees")
        peel = alive.dup(mask=~indegrees.S, name="peel")
        if peel.nvals == 0:
            cache["is_acyclic"] = False
            return False
        alive(~peel.S, replace) << alive
    cache["is_acyclic"] = True
    return True


# The most (source, node) slots one block of a walk from many sources holds; its bitmap is this
# many bytes. A graph of up to 8192 nodes is walked in one block.
_BLOCK_SLOTS = 2**26


def _blocks(A, least):
    """The sources with at least `least` out-edges, in blocks as large as `_BLOCK_SLOTS` allows.

    The others have nothing to walk: a node with no out-edge reaches nothing, and the out-edge
    of a node with one is the only way to its head, which the reduction keeps.
    """
    counts = A.reduce_rowwise(agg.count).new(name="out_degrees")
    ids, counts = counts.to_coo()
    ids = ids[counts >= least]
    size = max(1, _BLOCK_SLOTS // max(A.nrows, 1))
    return [ids[start : start + size] for start in range(0, len(ids), size)]


def _out_edges(A, sources):
    """The out-edges of `sources`, one row each, as True."""
    return unary.one[bool](A[sources, :].new()).new(name="out_edges")


def _walk(A, frontier, limit=None):
    """Where each row of `frontier` stands and everything it reaches from there.

    A breadth-first search from every row at once, one product per level. None once more than
    `limit` entries are reached.
    """
    reached = _visited(frontier.dup(name="reached"))
    any_pair_bool = any_pair[bool]
    while frontier.nvals > 0:
        frontier(~reached.S, replace) << any_pair_bool(frontier @ A)
        reached(frontier.S) << True
        if limit is not None and reached.nvals > limit:
            return None
    return reached


def _stacked(blocks, n):
    """(sources, rows) blocks, in order of their sources, as one n by n matrix of True."""
    counts = np.zeros(n, np.int64)
    cols = []
    for sources, rows in blocks:
        exported = rows.ss.export("csr", sort=True, give_ownership=True)
        counts[sources] = np.diff(exported["indptr"])
        cols.append(exported["col_indices"])
    if not cols:
        return Matrix(bool, n, n)
    indptr = np.concatenate(([0], np.cumsum(counts)))
    return Matrix.from_csr(indptr, np.concatenate(cols), True, nrows=n, ncols=n)


def _reachability(A, limit):
    """(i, j) when a path of one or more edges leads from i to j; None past `limit` entries.

    So the diagonal holds each node on a cycle, a self-loop included.
    """
    blocks = []
    total = 0
    for sources in _blocks(A, 1):
        reached = _walk(A, _out_edges(A, sources), None if limit is None else limit - total)
        if reached is None:
            return None
        total += reached.nvals
        blocks.append((sources, reached))
    return _stacked(blocks, A.nrows)


def transitive_closure(G, reflexive=False, *, limit=None):
    """The edges of `G`'s transitive closure, as a matrix of True over `G`'s ids.

    (i, j) for each path from i to j, and every edge of `G`. `reflexive` True adds a self-loop at
    every node, False one at each node on a cycle, and None none: NetworkX's choices. A cycle of
    an undirected graph is one that does not walk back along an edge, so there False adds none.
    None when the closure would hold more than `limit` pairs, an undirected pair counted both
    ways and each node with itself.
    """
    A = G._A
    n = A.nrows
    if G.is_directed():
        R = _reachability(A, limit)
        if R is None:
            return None
        if reflexive is False:
            return R
    else:
        labels = component_labels(A)
        sizes = np.bincount(labels, minlength=n)
        if limit is not None and int(sizes @ sizes) > limit:
            return None
        # Every pair in one component, each node with itself.
        C = Matrix.from_coo(np.arange(n), labels, True, nrows=n, ncols=n)
        R = any_pair[bool](C @ C.T).new(name="transitive_closure")
    if reflexive is True:
        if G.is_directed():
            R(binary.any) << Vector.from_scalar(True, n).diag()
        return R
    # No self-loop but those `G` has.
    E = select.offdiag(R).new(name="transitive_closure")
    E(binary.any) << unary.one[bool](select.diag(A).new())
    return E


def transitive_reduction(G):
    """The edges of acyclic `G` that no path of two or more edges gives, as True over `G`'s ids."""
    A = G._A
    implied = []
    for sources in _blocks(A, 2):
        out = _out_edges(A, sources)
        further = _walk(A, any_pair[bool](out @ A).new(name="frontier"))
        implied.append((sources, out.dup(mask=further.S)))
    implied = _stacked(implied, A.nrows)
    return unary.one[bool](A).new(mask=~implied.S, name="transitive_reduction")
