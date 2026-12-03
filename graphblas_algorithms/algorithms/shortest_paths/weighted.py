import math
from itertools import pairwise

import numpy as np
from graphblas import Matrix, Vector, binary, indexunary, monoid, replace, select, unary
from graphblas.dtypes import lookup_dtype
from graphblas.semiring import any_pair, min_plus

from .._bfs import _bfs_level, _bfs_levels, _bfs_parent
from .._helpers import checked_sum_type
from ..exceptions import NoPath, Unbounded

__all__ = [
    "bellman_ford_path",
    "bellman_ford_path_length",
    "bellman_ford_path_lengths",
    "dijkstra_path_length",
    "dijkstra_path_lengths",
    "multi_source_dijkstra_path_length",
    "negative_edge_cycle",
    "single_source_bellman_ford_path_length",
]


def _length_dtype(G, A, dtype=None):
    """`dtype`, or else the lengths' dtype over `A`, which is `G` without self-loops.

    A graph with no edge between two nodes has only zero lengths, NetworkX's integer 0. Other
    lengths are added as `checked_sum_type` says, which raises OverflowError where integer ones
    could reach 2**63.
    """
    if dtype is not None:
        return dtype
    return int if A.nvals == 0 else checked_sum_type(G, "path")


def _level_cutoff(weight, count, cutoff):
    """The most edges weighing `weight` a walk within `cutoff` has, or None for no bound.

    NetworkX drops a length `x` where `x > cutoff`, so a NaN weight or cutoff drops nothing,
    and the source is always reached. A walk of `count - 1` edges is the longest there is.
    """
    if cutoff is None or not (count - 1) * weight > cutoff:
        return None
    if cutoff < weight:
        return 0  # the source alone, as for a zero weight and a negative cutoff
    edges = int(cutoff // weight)
    # `//` floors the exact quotient; the lengths are products rounded to nearest
    return edges + 1 if (edges + 1) * weight <= cutoff else edges


def _levels_to_lengths(levels, weight):
    """`levels`, a Vector or Matrix of walks' edge counts, as lengths of edges weighing `weight`.

    A source keeps its length 0 when `weight` is NaN or inf, as it does in NetworkX.
    """
    if weight != 1:
        # A Python number: a UINT64 Scalar would multiply in FP64
        levels(levels.V) << levels.apply(binary.times, right=weight)
    return levels


def _iso_walks(G, weight, cutoff):
    """`(weight, levels)`: what each edge of an iso-valued `G` weighs, and its level cutoff.

    Where no edge joins two nodes no walk leaves a source, whose length is NetworkX's integer
    0 whatever a self-loop weighs, inf included, which integer lengths do not hold.
    """
    if G.get_property("offdiag").nvals == 0:
        return 1, None
    return weight, _level_cutoff(weight, G._A.nrows, cutoff)


def _bellman_ford_path_length(G, source, target=None, *, cutoff=None, name):
    # No need for `is_weighted=` keyword, b/c this is assumed to be weighted (I think)
    src_id = G._key_to_id[source]
    if target is not None:
        dst_id = G._key_to_id[target]
    else:
        dst_id = None

    if G.get_property("is_iso"):
        # If the edges are iso-valued (and positive), then we can simply do level BFS
        is_negative, iso_value = G.get_properties("has_negative_edges+ iso_value")
        if not is_negative:
            dtype = _length_dtype(G, G.get_property("offdiag"))
            weight, cutoff = _iso_walks(G, iso_value.get(), cutoff)
            d = _bfs_level(G, source, target, cutoff=cutoff, dtype=dtype)
            d = _levels_to_lengths(d, weight)
            if dst_id is not None:
                d = d.get(dst_id)
                if d is None:
                    raise NoPath(f"node {target} not reachable from {source}")
            return d
        # It's difficult to detect negative cycles with BFS
        if G._A[src_id, src_id].get() is not None:
            raise Unbounded("Negative cycle detected.")
        if not G.is_directed() and G._A[src_id, :].nvals > 0:
            # For undirected graphs, any negative edge is a cycle
            raise Unbounded("Negative cycle detected.")

    # Use `offdiag` instead of `A`, b/c self-loops don't contribute to the result,
    # and negative self-loops are easy negative cycles to avoid.
    # We check if we hit a self-loop negative cycle at the end.
    if dst_id is None:
        A, has_negative_diagonal = G.get_properties("offdiag has_negative_diagonal")
    else:
        A, is_negative, has_negative_diagonal = G.get_properties(
            "offdiag has_negative_edges- has_negative_diagonal"
        )
    dtype = _length_dtype(G, A)
    n = A.nrows
    d = Vector(dtype, n, name="single_source_bellman_ford_path_length")
    d[src_id] = 0
    cur = d.dup(name="cur")
    mask = Vector(bool, n, name="mask")
    one = unary.one[bool]
    for _i in range(n - 1):
        # This is a slightly modified Bellman-Ford algorithm.
        # `cur` is the current frontier of values that improved in the previous iteration.
        # This means that in this iteration we drop values from `cur` that are not better.
        cur << min_plus[dtype](cur @ A)
        if cutoff is not None:
            cur << select.valuele(cur, cutoff)

        # Mask is True where cur not in d or cur < d
        mask << one(cur)
        mask(binary.second) << binary.lt(cur & d)

        # Drop values from `cur` that didn't improve
        cur(mask.V, replace) << cur
        if cur.nvals == 0:
            break
        # Update `d` with values that improved
        d(cur.S) << cur
        if dst_id is not None and not is_negative and not has_negative_diagonal:
            # Limit exploration if we have a target; with negative values, NetworkX raises for
            # any negative cycle the walk reaches, so the walk goes everywhere.
            cutoff = cur.get(dst_id, cutoff)
    else:
        # Check for negative cycle when for loop completes without breaking
        cur << min_plus[dtype](cur @ A)
        if cutoff is not None:
            cur << select.valuele(cur, cutoff)
        mask << binary.lt(cur & d)
        if mask.reduce(monoid.lor).get(False):
            raise Unbounded("Negative cycle detected.")
    if has_negative_diagonal:
        # We removed diagonal entries above, so check if we visited one with a negative weight
        diag = G.get_property("diag")
        cur << select.valuelt(diag, 0)
        if any_pair(d @ cur):
            raise Unbounded("Negative cycle detected.")
    if dst_id is not None:
        d = d.get(dst_id)
        if d is None:
            raise NoPath(f"node {target} not reachable from {source}")
    return d


def single_source_bellman_ford_path_length(
    G, source, *, cutoff=None, name="single_source_bellman_ford_path_length"
):
    return _bellman_ford_path_length(G, source, cutoff=cutoff, name=name)


def bellman_ford_path_length(G, source, target):
    return _bellman_ford_path_length(G, source, target, name="bellman_ford_path_length")


def bellman_ford_path_lengths(G, nodes=None, *, expand_output=False, dtype=None, cutoff=None):
    """Extra parameters: expand_output, dtype, cutoff

    Parameters
    ----------
    expand_output : bool, default False
        When False, the returned Matrix has one row per node in nodes.
        When True, the returned Matrix has the same shape as the input Matrix.
    dtype : dtype, optional
        The lengths' dtype. By default the values' own, or INT64 for integers, which raises
        OverflowError where a length could reach 2**63; a caller whose answer is a float can
        pass a floating-point type instead.
    cutoff : number, optional
        Only lengths at most `cutoff` are kept, as a value of the lengths' dtype; a source's
        own 0 always is.
    """
    # Same algorithms as in `single_source_bellman_ford_path_length`, but with
    # `Cur` as a Matrix with each row corresponding to a source node.
    if G.get_property("is_iso"):
        is_negative, iso_value = G.get_properties("has_negative_edges+ iso_value")
        if not is_negative:
            dtype = _length_dtype(G, G.get_property("offdiag"), dtype)
            weight, levels = _iso_walks(G, iso_value.get(), cutoff)
            D = _bfs_levels(G, nodes, cutoff=levels, dtype=dtype)
            D = _levels_to_lengths(D, weight)
            if nodes is not None and expand_output and D.ncols != D.nrows:
                ids = G.list_to_ids(nodes)
                rv = Matrix(D.dtype, D.ncols, D.ncols, name=D.name)
                rv[ids, :] = D
                return rv
            return D
        if not G.is_directed():
            # For undirected graphs, any negative edge is a cycle
            if nodes is not None:
                ids = G.list_to_ids(nodes)
                if G._A[ids, :].nvals > 0:
                    raise Unbounded("Negative cycle detected.")
            elif G._A.nvals > 0:
                raise Unbounded("Negative cycle detected.")

    A, has_negative_diagonal = G.get_properties("offdiag has_negative_diagonal")
    dtype = _length_dtype(G, A, dtype)
    n = A.nrows
    if nodes is None:
        # TODO: `D = Vector.from_scalar(0, n, dtype).diag()`
        D = Vector(dtype, n, name="bellman_ford_path_lengths_vector")
        D << 0
        D = D.diag(name="bellman_ford_path_lengths")
    else:
        ids = G.list_to_ids(nodes)
        D = Matrix.from_coo(
            np.arange(len(ids), dtype=np.uint64),
            ids,
            0,
            dtype,
            nrows=len(ids),
            ncols=n,
            name="bellman_ford_path_lengths",
        )
    Cur = D.dup(name="Cur")
    Mask = Matrix(bool, D.nrows, D.ncols, name="Mask")
    one = unary.one[bool]
    for _i in range(n - 1):
        Cur << min_plus[dtype](Cur @ A)
        if cutoff is not None:
            Cur << select.valuele(Cur, cutoff)
        Mask << one(Cur)
        Mask(binary.second) << binary.lt(Cur & D)
        Cur(Mask.V, replace) << Cur
        if Cur.nvals == 0:
            break
        D(Cur.S) << Cur
    else:
        Cur << min_plus[dtype](Cur @ A)
        if cutoff is not None:
            Cur << select.valuele(Cur, cutoff)
        Mask << binary.lt(Cur & D)
        if Mask.reduce_scalar(monoid.lor):
            raise Unbounded("Negative cycle detected.")
    if has_negative_diagonal:
        diag = G.get_property("diag")
        cur = select.valuelt(diag, 0)
        if any_pair(D @ cur).nvals > 0:
            raise Unbounded("Negative cycle detected.")
    if nodes is not None and expand_output and D.ncols != D.nrows:
        rv = Matrix(D.dtype, n, n, name=D.name)
        rv[ids, :] = D
        return rv
    return D


def _reconstruct_path_from_parents(G, parents, src, dst, target):
    indices, values = parents.to_coo(sort=False)
    d = dict(zip(indices.tolist(), values.tolist(), strict=True))
    if dst not in d:
        raise NoPath(f"Target {target} cannot be reached from given sources")
    cur = dst
    path = [cur]
    while cur != src:
        cur = d[cur]
        path.append(cur)
    return G.list_to_keys(reversed(path))


def bellman_ford_path(G, source, target):
    src_id = G._key_to_id[source]
    dst_id = G._key_to_id[target]
    if G.get_property("is_iso"):
        # If the edges are iso-valued (and positive), then we can simply do level BFS
        is_negative = G.get_property("has_negative_edges+")
        if not is_negative:
            p = _bfs_parent(G, source, target)
            return _reconstruct_path_from_parents(G, p, src_id, dst_id, target)
        if not G.is_directed() and G._A[src_id, :].nvals > 0:
            # Every edge is negative, and an undirected one at the source is a cycle.
            raise Unbounded("Negative cycle detected.")
    A, is_negative, has_negative_diagonal = G.get_properties(
        "offdiag has_negative_edges- has_negative_diagonal"
    )
    dtype = _length_dtype(G, A)
    cutoff = None
    n = A.nrows
    d = Vector(dtype, n, name="bellman_ford_path_length")
    d[src_id] = 0
    p = Vector(int, n, name="bellman_ford_path_parent")
    p[src_id] = src_id

    prev = d.dup(name="prev")
    cur = Vector(dtype, n, name="cur")
    indices = Vector(int, n, name="indices")
    mask = Vector(bool, n, name="mask")
    B = Matrix(dtype, n, n, name="B")
    Indices = Matrix(int, n, n, name="Indices")
    cols = prev.to_coo(values=False)[0]
    one = unary.one[bool]
    for _i in range(n - 1):
        # This is a slightly modified Bellman-Ford algorithm.
        # `cur` is the current frontier of values that improved in the previous iteration.
        # This means that in this iteration we drop values from `cur` that are not better.
        cur << min_plus[dtype](prev @ A)
        if cutoff is not None:
            cur << select.valuele(cur, cutoff)

        # Mask is True where cur not in d or cur < d
        mask << one(cur)
        mask(binary.second) << binary.lt(cur & d)

        # Drop values from `cur` that didn't improve
        cur(mask.V, replace) << cur
        if cur.nvals == 0:
            break
        # Update `d` with values that improved
        d(cur.S) << cur
        if not is_negative and not has_negative_diagonal:
            # Limit exploration if we have a target; as in `_bellman_ford_path_length`
            cutoff = cur.get(dst_id, cutoff)

        # Now try to find the parents!
        # This is also not standard. Typically, UDTs and UDFs are used to keep
        # track of both the minimum element and the parent id at the same time.
        # Only include rows and columns that were used this iteration.
        rows = cols
        cols = cur.to_coo(values=False)[0]
        B.clear()
        B[rows, cols] = A[rows, cols]

        # Reverse engineer to determine parent
        B << binary.plus(prev & B)
        B << binary.iseq(B & cur)
        B << select.valuene(B, False)
        Indices << indexunary.rowindex(B)
        indices << Indices.reduce_columnwise(monoid.min)
        p(indices.S) << indices
        prev, cur = cur, prev
    else:
        # Check for negative cycle when for loop completes without breaking
        cur << min_plus[dtype](prev @ A)
        if cutoff is not None:
            cur << select.valuele(cur, cutoff)
        mask << binary.lt(cur & d)
        if mask.reduce(monoid.lor).get(False):
            raise Unbounded("Negative cycle detected.")
    if has_negative_diagonal:
        # A negative self-loop on any node the walk reached, as in `_bellman_ford_path_length`
        cur << select.valuelt(G.get_property("diag"), 0)
        if any_pair(d @ cur):
            raise Unbounded("Negative cycle detected.")
    return _reconstruct_path_from_parents(G, p, src_id, dst_id, target)


def negative_edge_cycle(G):
    # TODO: use a heuristic to try to stop early
    if G.is_directed():
        deg = "total_degrees-"
    else:
        deg = "degrees-"
    A, degrees, has_negative_diagonal, has_negative_edges = G.get_properties(
        f"offdiag {deg} has_negative_diagonal has_negative_edges-"
    )
    if has_negative_diagonal:
        return True
    if not has_negative_edges:
        return False
    dtype = _length_dtype(G, A)
    n = A.nrows
    # Begin from every node that has edges
    d = Vector(dtype, n, name="negative_edge_cycle")
    d(degrees.S) << 0
    cur = d.dup(name="cur")
    mask = Vector(bool, n, name="mask")
    one = unary.one[bool]
    for _i in range(n - 1):
        cur << min_plus[dtype](cur @ A)
        mask << one(cur)
        mask(binary.second) << binary.lt(cur & d)
        cur(mask.V, replace) << cur
        if cur.nvals == 0:
            return False
        d(cur.S) << cur
    cur << min_plus[dtype](cur @ A)
    mask << binary.lt(cur & d)
    if mask.reduce(monoid.lor):
        return True
    return False


# Dijkstra
#
# With no negative or NaN weight, adding an edge never shortens a walk, so the length NetworkX's
# Dijkstra gives a node is the least sum over the walks to it: what min-plus finds.

# Rows of lengths found at a time, so that a batch holds about 2**22 entries.
_BATCH_ENTRIES = 2**22


def _dijkstra_cutoff(cutoff, np_type):
    """`cutoff` as a value of the lengths' type that keeps what NetworkX keeps, or None for all.

    NetworkX drops a length `x` where `x > cutoff`, so a NaN cutoff drops none. Lengths here
    are never negative, so a negative cutoff keeps only the sources.
    """
    if cutoff is None or (isinstance(cutoff, float) and math.isnan(cutoff)):
        return None
    if np_type.kind == "f":
        if cutoff == math.inf:
            return None
        if cutoff == -math.inf:
            return -1.0
        value = float(cutoff)
        if value > cutoff:  # an integer that rounds up: the float below it keeps the same
            value = math.nextafter(value, -math.inf)
        return value
    if cutoff < 0:
        return -1
    if cutoff >= 2**63 - 1:
        return None
    return int(cutoff)  # its floor, as it is not negative


def dijkstra_path_lengths(G, nodes=None, *, cutoff=None):
    """Yield `(source id, ids, lengths)` per source in `nodes`, every node if None.

    `ids` lists the nodes the source reaches within `cutoff`: the source, its length the
    integer 0, and then the others by increasing length, equal lengths in id order. A
    negative or NaN weight is not read as NetworkX's Dijkstra reads it, which follows the
    order of its walk; the lengths are then Bellman-Ford's.
    """
    if nodes is None:
        nodes = list(G)
    dtype = _length_dtype(G, G.get_property("offdiag"))
    cutoff = _dijkstra_cutoff(cutoff, lookup_dtype(dtype).np_type)
    batch = max(1, min(len(nodes), _BATCH_ENTRIES // max(len(G), 1)))
    for start in range(0, len(nodes), batch):
        keys = nodes[start : start + batch]
        ids = G.list_to_ids(keys).astype(np.int64)
        D = bellman_ford_path_lengths(G, keys, dtype=dtype, cutoff=cutoff)
        rows, cols, vals = D.to_coo()  # by row, then by id
        rows = rows.astype(np.int64)
        rowptr = np.zeros(D.nrows + 1, np.int64)
        np.cumsum(np.bincount(rows, minlength=D.nrows), out=rowptr[1:])
        # Lengths are not negative, so -1 puts the source first, ahead of any other at 0.
        key = np.where(cols == ids[rows], -1, vals)
        order = np.empty(rows.size, np.int64)
        for lo, hi in pairwise(rowptr.tolist()):
            order[lo:hi] = lo + np.argsort(key[lo:hi], kind="stable")
        cols = cols[order].tolist()
        vals = vals[order].tolist()
        for i, src in enumerate(ids.tolist()):
            lo, hi = rowptr[i], rowptr[i + 1]
            lengths = vals[lo:hi]
            lengths[0] = 0  # NetworkX's integer 0 for the source
            yield src, cols[lo:hi], lengths


def _dijkstra_vector(G, ids, *, cutoff=None, dst_id=None):
    """The least length from any node in `ids` to each node it reaches within `cutoff`.

    A walk is relaxed one edge a round from the nodes whose length improved in the last one,
    as in `bellman_ford_path_lengths`, but from all of `ids` at once. With `dst_id`, a walk
    longer than the length found to it is dropped, so only its length is then the least.
    """
    A = G.get_property("offdiag")
    dtype = _length_dtype(G, A)
    cutoff = _dijkstra_cutoff(cutoff, lookup_dtype(dtype).np_type)
    n = A.nrows
    d = Vector.from_coo(np.unique(ids), 0, dtype, size=n, name="dijkstra_path_length")
    cur = d.dup(name="cur")
    mask = Vector(bool, n, name="mask")
    one = unary.one[bool]
    for _i in range(n - 1):
        cur << min_plus[dtype](cur @ A)
        if cutoff is not None:
            cur << select.valuele(cur, cutoff)
        mask << one(cur)
        mask(binary.second) << binary.lt(cur & d)
        cur(mask.V, replace) << cur
        if cur.nvals == 0:
            break
        d(cur.S) << cur
        if dst_id is not None:
            # Weights are not negative, so no walk past this length makes a shorter one.
            cutoff = cur.get(dst_id, cutoff)
    return d


def multi_source_dijkstra_path_length(G, sources, *, cutoff=None):
    """A Vector of the least length from any of `sources` to each node within `cutoff`.

    Each source is at 0, whatever `cutoff` is. Where no weight is negative or NaN these are the
    lengths NetworkX's Dijkstra gives; elsewhere its lengths follow the order of its walk.
    """
    return _dijkstra_vector(G, G.list_to_ids(sources), cutoff=cutoff)


def dijkstra_path_length(G, source, target):
    """The least length from `source` to `target`, as `multi_source_dijkstra_path_length`."""
    src_id = G._key_to_id[source]
    dst_id = G._key_to_id[target]
    d = _dijkstra_vector(G, [src_id], dst_id=dst_id).get(dst_id)
    if d is None:
        raise NoPath(f"node {target} not reachable from {source}")
    return d
