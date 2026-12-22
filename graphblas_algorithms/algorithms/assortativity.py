import math

import numpy as np
from graphblas import Matrix, Vector, binary, dtypes, monoid
from graphblas.semiring import plus_pair, plus_second, plus_times

from ._helpers import checked_sum_type, float_type, undirected_degrees

__all__ = [
    "average_degree_connectivity",
    "average_neighbor_degree",
    "degree_assortativity_coefficient",
    "degree_mixing",
]


def _degrees(G, kind, *, weighted=False):
    """The "in", "out" or "in+out" degree of each node, or the degree if `G` is undirected.

    The weighted degree is the sum of the weights of the edges. A node with no edges has no entry.
    """
    directed = G.is_directed()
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


def average_neighbor_degree(G, source="out", target="out", *, weighted=False, mask=None):
    """The average degree of each node's neighbors.

    In a directed graph, `source` says which neighbors ("in", "out" or "in+out") and `target` says
    which of their degrees. With `weighted`, a neighbor counts in proportion to the weight of the
    edge to it; its own degree is still a number of edges. A missing entry is 0.
    """
    totals = _neighbor_degrees(G, source, target, weighted=weighted)
    counts = _degrees(G, source, weighted=weighted).select("!=", 0)
    return binary.truediv(totals & counts).new(mask=mask, name="average_neighbor_degree")


def average_degree_connectivity(G, source="in+out", target="in+out", *, weighted=False, nodes=None):
    """The average degree of the neighbors of all nodes with degree `k`, for each `k`.

    The Vector has an entry at each `k` that is the degree of a node in `nodes`, or in `G` if not
    given. In a directed graph, `source` and `target` ("in", "out" or "in+out") say which degree of
    the node and which of its neighbors' is meant. The neighbors are the predecessors if `source` is
    "in", and otherwise the successors. With `weighted`, a neighbor counts in proportion to the
    weight of the edge to it, but `k` and its own degree are still numbers of edges.
    """
    k = _degrees(G, source).to_dense(fill_value=0)
    neighbors = "in" if source == "in" else "out"
    totals = _neighbor_degrees(G, neighbors, target, weighted=weighted).to_dense(fill_value=0)
    counts = _degrees(G, source, weighted=weighted).to_dense(fill_value=0)
    if nodes is not None:
        ids = G.list_to_ids(nodes)
        k, totals, counts = k[ids], totals[ids], counts[ids]
    totals = np.bincount(k, weights=totals)
    counts = np.bincount(k, weights=counts)
    averages = totals / np.where(counts == 0, 1, counts)
    present = np.unique(k)
    return Vector.from_coo(
        present, averages[present], size=averages.size, name="average_degree_connectivity"
    )


def degree_mixing(G, x="out", y="in", *, weighted=False, nodes=None):
    """How many edges go from a node of one degree to a node of another, for each two degrees.

    Returns the degrees in increasing order, and a Matrix with the number of edges from nodes with
    the degree of the row to nodes with the degree of the column. In a directed graph, `x` is the
    kind of degree of the first node, and `y` of the second ("in", "out" or "in+out"). An undirected
    edge counts once in each direction, and a self-loop once. With `nodes`, count only the edges
    between them.
    """
    n = len(G)
    ids = np.arange(n) if nodes is None else G.list_to_ids(nodes)
    k = ids.size
    kinds = [x, y] if G.is_directed() and x != y else [x]
    degrees = [_degrees(G, kind, weighted=weighted).to_dense(fill_value=0)[ids] for kind in kinds]
    degrees, codes = np.unique(np.concatenate(degrees), return_inverse=True)
    starts = Matrix.from_coo(codes[:k], ids, True, nrows=degrees.size, ncols=n)
    ends = Matrix.from_coo(ids, codes[-k:], True, nrows=n, ncols=degrees.size)
    counts = plus_pair[dtypes.INT64](G._A @ ends).new()
    counts = plus_second[dtypes.INT64](starts @ counts).new()
    rows, cols, _ = counts.to_coo(values=False)
    present = np.union1d(rows, cols)
    return degrees[present], counts[present, present].new(name="degree_mixing")


def degree_assortativity_coefficient(G, x="out", y="in", *, weighted=False, nodes=None):
    """The correlation between the degrees of the two ends of an edge, from -1 to 1.

    It is positive if nodes tend to be joined to nodes of a similar degree, and nan if all edges
    start, or all end, at nodes of one degree. The arguments are as in `degree_mixing`.
    """
    degrees, counts = degree_mixing(G, x, y, weighted=weighted, nodes=nodes)
    if degrees.dtype.kind == "c":
        raise TypeError("The edge weights must be real numbers, not complex")
    rows, cols, counts = counts.to_coo()
    if counts.size == 0:
        return math.nan
    share = counts / counts.sum()
    deviations = []
    for ends in [degrees[rows], degrees[cols]]:
        # Weighted degrees that should be equal may differ by rounding
        if np.ptp(ends) <= 1e-12 * np.abs(ends).max():
            return math.nan
        deviations.append(ends - share @ ends)
    dx, dy = deviations
    return float(share @ (dx * dy) / math.sqrt((share @ dx**2) * (share @ dy**2)))
