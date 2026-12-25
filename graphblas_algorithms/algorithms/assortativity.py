import math

import numpy as np
from graphblas import Matrix, Vector, binary, dtypes, monoid, unary
from graphblas.semiring import plus_pair, plus_second, plus_times

from ._helpers import (
    as_graph,
    check_argument,
    check_real,
    checked_sum_type,
    float_type,
    no_negative_weights,
    undirected_degrees,
)

__all__ = [
    "attribute_assortativity_coefficient",
    "attribute_mixing",
    "average_degree_connectivity",
    "average_neighbor_degree",
    "degree_assortativity_coefficient",
    "degree_mixing",
    "numeric_assortativity_coefficient",
]

_ROUNDING = 1e-12  # sums of weights that differ by less than this, relatively, count as equal


def _degrees(G, kind, *, weighted=False):
    """The "in", "out" or "in+out" degree of each node, or the degree if `G` is undirected.

    The weighted degree is the sum of the weights of the edges. A node with no edges has no entry.
    """
    directed = G.is_directed()
    if directed and kind not in ("in", "out", "in+out"):
        raise ValueError(f'A kind of degree is "in", "out" or "in+out"; got {kind!r}')
    if not weighted:
        if not directed:
            return undirected_degrees(G)
        names = {"in": "column_degrees+", "out": "row_degrees+", "in+out": "total_degrees+"}
        return G.get_property(names[kind])
    A = G._A
    dtype = dtypes.unify(checked_sum_type(G, "sum", count=2), dtypes.INT64)
    plus = monoid.plus[dtype]
    degrees = Vector(dtype, A.nrows)
    if not directed or "out" in kind:
        degrees << A.reduce_rowwise(plus)
    if directed and "in" in kind:
        degrees(plus) << A.reduce_columnwise(plus)
    if not directed and G.get_property("has_self_edges"):
        degrees(plus) << G.get_property("diag")
    return degrees


def _neighbor_degrees(G, neighbors, target, *, weighted):
    """The sum of the `target` degrees of each node's `neighbors`, times the edge weights."""
    A = G._A
    directed = G.is_directed()
    dtype = float_type(A) if weighted else dtypes.FP64
    semiring = (plus_times if weighted else plus_second)[dtype]
    degrees = _degrees(G, target)
    totals = Vector(dtype, A.nrows)
    if not directed or "out" in neighbors:
        totals << semiring(A @ degrees)
    if directed and "in" in neighbors:
        totals(binary.plus) << semiring(A.T @ degrees)
    return totals


@no_negative_weights
def average_neighbor_degree(G, source="out", target="out", *, weighted=False, mask=None):
    """The average degree of each node's neighbors.

    In a directed graph, `source` says which neighbors ("in", "out" or "in+out") and `target` says
    which of their degrees. With `weighted`, a neighbor counts in proportion to the weight of the
    edge to it, which must not be negative; its own degree is still a number of edges. A missing
    entry is 0. `mask`, such as `v.S`, says which nodes to answer for; by default all.
    """
    G = as_graph(G)
    totals = _neighbor_degrees(G, source, target, weighted=weighted)
    counts = _degrees(G, source, weighted=weighted).select("!=", 0)
    return binary.truediv(totals & counts).new(mask=mask, name="average_neighbor_degree")


@no_negative_weights
def average_degree_connectivity(G, source="in+out", target="in+out", *, weighted=False, nodes=None):
    """The average degree of the neighbors of all nodes with degree `k`, for each `k`.

    The Vector has an entry at each `k` that is the degree of a node in `nodes`, or in `G` if not
    given. In a directed graph, `source` and `target` ("in", "out" or "in+out") say which degree of
    the node and which of its neighbors' is meant. The neighbors are the predecessors if `source` is
    "in", and otherwise the successors. With `weighted`, a neighbor counts in proportion to the
    weight of the edge to it, which must not be negative, but `k` and its own degree are still
    numbers of edges.

    A Matrix is read as directed, even if symmetric. For an undirected graph pass `Graph(A)`.
    """
    G = as_graph(G)
    k = _degrees(G, source).to_dense(fill_value=0)
    neighbors = "in" if source == "in" else "out"
    if weighted:
        check_real(G._A, "The edge weights")
    totals = _neighbor_degrees(G, neighbors, target, weighted=weighted).to_dense(fill_value=0)
    counts = _degrees(G, source, weighted=weighted).to_dense(fill_value=0)
    if nodes is not None:
        ids = G.list_to_ids(nodes)
        k, totals, counts = k[ids], totals[ids], counts[ids]
    totals = np.bincount(k, weights=totals)
    counts = np.bincount(k, weights=counts)
    with np.errstate(invalid="ignore"):  # weights of inf have no average
        averages = totals / np.where(counts == 0, 1, counts)
    present = np.unique(k)
    return Vector.from_coo(
        present, averages[present], size=averages.size, name="average_degree_connectivity"
    )


def _mixing(G, x_ids, x, y_ids, y, rounding=0):
    """Count the edges from the nodes `x_ids` to the nodes `y_ids` by the values `x` and `y` there.

    Returns the values at the ends of these edges in increasing order, and a Matrix of the counts.
    Floats that differ by less than `rounding` times their size count as the least of them.
    """
    both = x if x is y else np.concatenate([x, y])  # sort them once if they are the same
    values, codes = np.unique(both, return_inverse=True)
    if rounding and values.dtype.kind == "f":
        size = np.abs(values)
        is_new = np.ones(values.size, bool)
        is_new[1:] = ~(np.diff(values) < rounding * np.minimum(size[1:], size[:-1]))  # also NaN
        values, codes = values[is_new], (np.cumsum(is_new) - 1)[codes]
    n = len(G)
    starts = Matrix.from_coo(codes[: x.size], x_ids, True, nrows=values.size, ncols=n)
    ends = Matrix.from_coo(y_ids, codes[both.size - y.size :], True, nrows=n, ncols=values.size)
    counts = plus_pair[dtypes.INT64](G._A @ ends).new()
    counts = plus_second[dtypes.INT64](starts @ counts).new()
    rows, cols, _ = counts.to_coo(values=False)
    present = np.union1d(rows, cols)
    return values[present], counts[present, present].new(name="mixing")


def _correlation(values, counts):
    """The correlation between the values at the two ends of an edge, given what `_mixing` does."""
    if values.dtype.kind == "c":
        raise TypeError("The values must be real numbers, not complex")
    rows, cols, counts = counts.to_coo()
    if counts.size == 0:
        return math.nan
    share = counts / counts.sum()
    if values.dtype.kind in "iu":
        # A float cannot tell 2**53 from 2**53 + 1; unsigned, no difference can overflow
        values = (values.astype(np.uint64) - values.min().astype(np.uint64)).astype(float)
    values = values.astype(float)
    if not np.isfinite(values).all():
        return math.nan
    deviations = []
    for ends in [values[rows], values[cols]]:
        if np.ptp(ends) == 0:
            return math.nan
        deviations.append(ends - share @ ends)
    dx, dy = deviations
    return float(share @ (dx * dy) / math.sqrt((share @ dx**2) * (share @ dy**2)))


def degree_mixing(G, x="out", y="in", *, weighted=False, nodes=None):
    """How many edges go from a node of one degree to a node of another, for each two degrees.

    Returns the degrees in increasing order, and a Matrix with the number of edges from nodes with
    the degree of the row to nodes with the degree of the column. In a directed graph, `x` is the
    kind of degree of the first node, and `y` of the second ("in", "out" or "in+out"). An undirected
    edge counts once in each direction, and a self-loop once. With `nodes`, count only the edges
    between them.

    With `weighted`, a degree is the sum of the weights. Sums that differ by less than 1e-12 of
    their size count as one degree, since rounding depends on the order in which they are added.
    """
    return _mix_degrees(as_graph(G), x, y, weighted=weighted, nodes=nodes)


def _mix_degrees(G, x, y, *, weighted, nodes, keys=None):
    """`degree_mixing`, or with `keys`, a sorted array, for degrees that were added elsewhere.

    A degree that differs from the nearest key only by rounding becomes that key.
    """
    ids = np.arange(len(G)) if nodes is None else G.list_to_ids(nodes)
    degrees = []
    for kind in [x, y] if G.is_directed() and x != y else [x]:
        degree = _degrees(G, kind, weighted=weighted).to_dense(fill_value=0)
        if keys is not None and keys.size and degree.dtype.kind == "f":
            degree = _at_keys(G, kind, degree, keys)
        degrees.append(degree[ids])
    # What is a key now stays one, and what is none is not merged with others
    return _mixing(G, ids, degrees[0], ids, degrees[-1], _ROUNDING if keys is None else 0)


def _at_keys(G, kind, degrees, keys):
    weights = G._A.to_coo(rows=False, columns=False)[2]
    if (weights == np.floor(weights)).all():
        return degrees  # sums of whole numbers are exact
    size = np.abs(degrees)
    if G.get_property("has_negative_edges+"):
        # Where weights cancel, the rounding is that of the weights
        H = G.with_matrix(G._A.apply(unary.abs))
        size = _degrees(H, kind, weighted=True).to_dense(fill_value=0)
    # Two sums of `num` numbers, added in any order, differ by less than `num * eps * size`. The key
    # may also be from another node, if `degree_mixing` took both degrees for one
    num = _degrees(G, kind).to_dense(fill_value=0)
    rounding = np.maximum(num * float(np.finfo(weights.dtype).eps), _ROUNDING) * size
    above = np.searchsorted(keys, degrees).clip(max=keys.size - 1)
    above, below = keys[above], keys[(above - 1).clip(min=0)]
    nearest = np.where(degrees - below < above - degrees, below, above)
    return np.where(np.abs(nearest - degrees) < rounding, nearest, degrees)


def degree_assortativity_coefficient(G, x="out", y="in", *, weighted=False, nodes=None):
    """The correlation between the degrees of the two ends of an edge, from -1 to 1.

    It is positive if nodes tend to be joined to nodes of a similar degree, and nan if all edges
    start, or all end, at nodes of one degree. The arguments are as in `degree_mixing`.
    """
    return _correlation(*degree_mixing(G, x, y, weighted=weighted, nodes=nodes))


def attribute_mixing(G, groups, nodes=None):
    """How many edges go from a node of one group to a node of another, for each two groups.

    `groups` is a Vector with a number for each node, which says what group it is in. Returns the
    groups in increasing order, and a Matrix with the number of edges from nodes in the group of
    the row to nodes in the group of the column. An undirected edge counts once in each direction,
    and a self-loop once. With `nodes`, count only the edges that start at one of them. An edge
    of a node with no group is not counted.
    """
    G = as_graph(G)
    check_argument(G, groups, "groups")
    y_ids, y = groups.to_coo()
    x_ids, x = y_ids, y
    if nodes is not None:
        chosen = np.isin(y_ids, G.list_to_ids(nodes))
        x_ids, x = y_ids[chosen], y[chosen]
    return _mixing(G, x_ids, x, y_ids, y)


def attribute_assortativity_coefficient(G, groups, nodes=None):
    """How much more often an edge joins two nodes of one group than it would by chance.

    It is 1 if every edge does, 0 if as many do as by chance or if there are no edges, and nan if
    there is one group. The arguments are as in `attribute_mixing`.
    """
    _, counts = attribute_mixing(G, groups, nodes)
    share = counts.apply(binary.truediv, right=max(counts.reduce_scalar().get(0), 1)).new()
    same = share.diag().reduce().get(0.0)
    by_chance = plus_times(share.reduce_columnwise() @ share.reduce_rowwise()).get(0.0)
    return math.nan if by_chance == 1 else (same - by_chance) / (1 - by_chance)


def numeric_assortativity_coefficient(G, values, nodes=None):
    """The correlation between the values at the two ends of an edge, from -1 to 1.

    `values` is a Vector with a real number for each node, an amount such as an age; for the labels
    of groups, use `attribute_assortativity_coefficient`. The result is nan if all edges start, or
    all end, at nodes with one value. With `nodes`, count only the edges that start at one of
    them. An edge of a node with no value is not counted.
    """
    G = as_graph(G)
    check_argument(G, values, "values")
    return _correlation(*attribute_mixing(G, values, nodes))
