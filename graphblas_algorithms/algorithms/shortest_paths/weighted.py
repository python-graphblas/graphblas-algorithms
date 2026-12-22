import numpy as np
from graphblas import Matrix, Vector, binary, indexunary, monoid, replace, select, unary
from graphblas.semiring import any_pair, min_plus

from .._bfs import walk, walk_each
from .._helpers import checked_sum_type
from ..exceptions import NoPath, Unbounded

__all__ = [
    "bellman_ford_path",
    "bellman_ford_path_length",
    "bellman_ford_path_lengths",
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


def without_nan(G):
    """`G`, or a copy without the edges whose weight is NaN: no path is shorter for taking one."""
    return _keep_edges(G, "without_nan", select.valuele)


def without_nan_and_inf(G):
    """`G`, or a copy without the edges whose weight is NaN or inf.

    With them gone, a node that only an infinite path reaches counts as not reached.
    """
    return _keep_edges(G, "without_nan_and_inf", select.valuelt)


def _keep_edges(G, name, compare):
    if G._A.dtype.np_type.kind != "f":
        return G

    def compute():
        A = compare(G._A, np.inf).new()  # false for NaN, whichever way it compares
        if A.nvals == G._A.nvals:
            return None
        return type(G)(A, key_to_id=G._key_to_id, weight=G._weight)

    H = G._cacheit(name, compute)
    return G if H is None else H


def _is_uniform(G):
    """Whether every weight is the same positive number, so that a length counts edges."""
    return G.get_property("is_iso") and 0 < G.get_property("iso_value").get() < np.inf


def _most_edges(cutoff, weight, n):
    """The most edges of `weight` that a path no longer than `cutoff` has; None for no limit."""
    if cutoff is None:
        return None
    if cutoff < weight:
        return 0
    # Added one by one, as a search adds them: 0.1 six times is 0.6, and 6 * 0.1 is more.
    lengths = np.cumsum(np.full(int(min(cutoff // weight + 1, n)), weight))
    return int(np.searchsorted(lengths, cutoff, side="right"))


def _bellman_ford_path_length(G, source, target=None, *, cutoff=None, name):
    # No need for `is_weighted=` keyword, b/c this is assumed to be weighted (I think)
    G = without_nan(G)
    if cutoff is not None and not cutoff < np.inf:
        cutoff = None  # inf, or NaN, which no length is greater than
    src_id = G._key_to_id[source]
    if target is not None:
        dst_id = G._key_to_id[target]
    else:
        dst_id = None

    if _is_uniform(G):
        # A Python number: a UINT64 Scalar would multiply in FP64
        weight = G.get_property("iso_value").get()
        dtype = _length_dtype(G, G.get_property("offdiag"))
        d, _ = walk(G, [src_id], target=dst_id, max_level=_most_edges(cutoff, weight, len(G)))
        d = d.dup(dtype, name=name)
        if weight != 1:
            d *= weight
        if dst_id is not None:
            d = d.get(dst_id)
            if d is None:
                raise NoPath(f"node {target} not reachable from {source}")
        return d
    if G.get_property("is_iso") and G.get_property("has_negative_edges+"):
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


def bellman_ford_path_lengths(G, nodes=None, *, expand_output=False, dtype=None):
    """Extra parameters: expand_output, dtype

    Parameters
    ----------
    expand_output : bool, default False
        When False, the returned Matrix has one row per node in nodes.
        When True, the returned Matrix has the same shape as the input Matrix.
    dtype : dtype, optional
        The lengths' dtype. By default the values' own, or INT64 for integers, which raises
        OverflowError where a length could reach 2**63; a caller whose answer is a float can
        pass a floating-point type instead.
    """
    # Same algorithms as in `single_source_bellman_ford_path_length`, but with
    # `Cur` as a Matrix with each row corresponding to a source node.
    G = without_nan(G)
    if _is_uniform(G):
        weight = G.get_property("iso_value").get()
        ids = G.list_to_ids(nodes)
        dtype = _length_dtype(G, G.get_property("offdiag"), dtype)
        D, _ = walk_each(G, ids, dtype=dtype)
        if weight != 1:
            D *= weight
        if nodes is not None and expand_output and D.ncols != D.nrows:
            rv = Matrix(D.dtype, D.ncols, D.ncols, name=D.name)
            rv[ids, :] = D
            return rv
        return D
    if G.get_property("is_iso") and G.get_property("has_negative_edges+") and not G.is_directed():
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
    # A walk back to its source that improves on 0 is a negative cycle. Looking there finds a
    # cycle through a source in as many steps as it has edges, instead of n.
    Sources = one(D).new(name="Sources") if G.get_property("has_negative_edges-") else None
    for _i in range(n - 1):
        Cur << min_plus[dtype](Cur @ A)
        Mask << one(Cur)
        Mask(binary.second) << binary.lt(Cur & D)
        Cur(Mask.V, replace) << Cur
        if Cur.nvals == 0:
            break
        if Sources is not None and binary.pair(Cur & Sources).new().nvals > 0:
            raise Unbounded("Negative cycle detected.")
        D(Cur.S) << Cur
    else:
        Cur << min_plus[dtype](Cur @ A)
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
        if len(path) > len(d):  # rounding made a cycle of weight 0 look negative
            raise Unbounded("Negative cycle detected.")
        cur = d[cur]
        path.append(cur)
    return G.list_to_keys(reversed(path))


def bellman_ford_path(G, source, target):
    G = without_nan(G)
    src_id = G._key_to_id[source]
    dst_id = G._key_to_id[target]
    if G.get_property("is_iso"):
        # If the edges are iso-valued (and positive), then we can simply do level BFS
        is_negative = G.get_property("has_negative_edges+")
        if not is_negative:
            _, p = walk(G, [src_id], target=dst_id, with_parent=True)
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
    G = without_nan(G)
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
