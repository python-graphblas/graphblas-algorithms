import numpy as np
from graphblas import select

__all__ = ["maximum_spanning_edges", "minimum_spanning_edges"]


def _forest(rows, cols, n):
    """The ranks of the minimum spanning forest of edges listed from lightest to heaviest.

    Edge `r` joins nodes `rows[r]` and `cols[r]`. No two edges share a rank, so the forest is
    unique and Boruvka's rounds find it: each component takes the lightest edge leaving it,
    and those edges join components without making a cycle. Each component points at the one
    its edge reaches; only two components that took the same edge point at each other, so
    once the lower of each such pair points at itself, every chain of pointers ends there.
    """
    nodes = np.arange(n)
    label = nodes  # each node's component, named by one of its nodes
    live = np.arange(len(rows))  # the edges that may still join two components
    none = np.iinfo(np.int64).max
    chosen = []
    while True:
        a = label[rows[live]]
        b = label[cols[live]]
        crossing = a != b
        live, a, b = live[crossing], a[crossing], b[crossing]
        if live.size == 0:
            break
        lightest = np.full(n, none)
        np.minimum.at(lightest, a, live)
        np.minimum.at(lightest, b, live)
        comps = np.flatnonzero(lightest != none)
        edges = lightest[comps]
        ends = label[rows[edges]]
        other = np.where(ends == comps, label[cols[edges]], ends)
        parent = nodes.copy()
        parent[comps] = other
        pair = (parent[other] == comps) & (comps < other)
        parent[comps[pair]] = comps[pair]
        chosen.append(edges[~pair])
        while not np.array_equal(grand := parent[parent], parent):
            parent = grand
        label = parent[label]
    if not chosen:
        return np.empty(0, np.int64)
    return np.sort(np.concatenate(chosen))


def _spanning_edges(G, *, maximum, ignore_nan):
    A = G._A
    if A.dtype.np_type.kind == "c":
        raise TypeError("Complex edge weights have no order")
    # A self-loop's weight is read like any other's; it never joins two components.
    rows, cols, vals = select.triu(A).new().to_coo()
    if vals.dtype.kind == "f" and np.isnan(vals).any():
        if not ignore_nan:
            raise ValueError("NaN found as an edge weight")
        keep = ~np.isnan(vals)
        rows, cols, vals = rows[keep], cols[keep], vals[keep]
    # A stable sort, so equal weights stay in the order `to_coo` gives, by their ends in node
    # order, and the forest is the same on every platform: NumPy's default sort orders equal
    # values one way on one CPU and another way on the next. Kruskal's sort keeps `G.edges()`
    # order, which is this one where each node's neighbors were added in node order.
    if maximum:
        # Heaviest first, equal weights still in that order, as Kruskal sorts negated weights.
        order = len(vals) - 1 - np.argsort(vals[::-1], kind="stable")[::-1]
    else:
        order = np.argsort(vals, kind="stable")
    rows = rows[order]
    cols = cols[order]
    tree = _forest(rows, cols, A.nrows)
    return rows[tree], cols[tree]


def minimum_spanning_edges(G, *, ignore_nan=False):
    """The edges of a minimum spanning forest of undirected `G`, lightest first.

    Returns the two ends of each edge as arrays of node ids, the lower id first. Among edges
    of equal weight the one whose lower id is lower, then whose higher id is lower, comes
    first. A NaN weight raises ValueError, unless `ignore_nan`, which leaves those edges out.
    """
    return _spanning_edges(G, maximum=False, ignore_nan=ignore_nan)


def maximum_spanning_edges(G, *, ignore_nan=False):
    """The edges of a maximum spanning forest of undirected `G`, heaviest first.

    As `minimum_spanning_edges`, with the order of the weights reversed and equal weights
    still in the same order.
    """
    return _spanning_edges(G, maximum=True, ignore_nan=ignore_nan)
