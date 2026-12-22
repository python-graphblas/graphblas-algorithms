import numpy as np
from graphblas import Matrix, select

__all__ = ["maximum_spanning_forest", "minimum_spanning_forest"]


def minimum_spanning_forest(G, *, ignore_nan=False):
    """The edges of least total weight that connect all that an undirected graph connects.

    Returns a symmetric Matrix with the weights of those edges. It is a tree if the graph is
    connected, and otherwise a tree for each component. Where weights tie there can be other
    forests of the same total.

    Raises ValueError if a weight is NaN, unless `ignore_nan`, which leaves such edges out.
    """
    return _spanning_forest(G, ignore_nan, maximum=False)


def maximum_spanning_forest(G, *, ignore_nan=False):
    """As `minimum_spanning_forest`, with the greatest total weight."""
    return _spanning_forest(G, ignore_nan, maximum=True)


def _spanning_forest(G, ignore_nan, *, maximum):
    A = G._A
    rows, cols, weights = select.triu(A).new().to_coo()
    if weights.dtype.kind == "c":
        raise TypeError("Complex edge weights have no order")
    if weights.dtype.kind == "f" and (nan := np.isnan(weights)).any():
        if not ignore_nan:
            first = nan.argmax()
            u, v = G.list_to_keys([int(rows[first]), int(cols[first])])
            raise ValueError(f"NaN found as an edge weight. Edge {(u, v)}")
        rows, cols, weights = rows[~nan], cols[~nan], weights[~nan]
    # Stable, so that ties go to the first edge in node order on every machine.
    if maximum:
        order = len(weights) - 1 - np.argsort(weights[::-1], kind="stable")[::-1]
    else:
        order = np.argsort(weights, kind="stable")
    rows, cols = rows[order], cols[order]
    chosen = _forest(rows, cols, A.nrows)
    rows, cols = rows[chosen], cols[chosen]
    F = Matrix.from_coo(np.r_[rows, cols], np.r_[cols, rows], True, nrows=A.nrows, ncols=A.ncols)
    return A.dup(mask=F.S, name="spanning_forest")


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
    return np.concatenate(chosen)
