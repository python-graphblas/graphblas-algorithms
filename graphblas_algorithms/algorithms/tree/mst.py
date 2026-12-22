import numpy as np
from graphblas import Matrix, binary, select
from graphblas.semiring import any_second

__all__ = ["maximum_spanning_forest", "minimum_spanning_forest", "minimum_spanning_forests"]


def minimum_spanning_forest(G, *, ignore_nan=False):
    """The edges of least total weight that connect all that an undirected graph connects.

    Returns a symmetric Matrix with the weights of those edges. It is a tree if the graph is
    connected, and otherwise a tree for each component. Where weights tie there can be other
    forests of the same total.

    Raises ValueError if a weight is NaN, unless `ignore_nan`, which leaves such edges out.
    """
    return _spanning_forest(G, *_ranked_edges(G, ignore_nan))


def maximum_spanning_forest(G, *, ignore_nan=False):
    """As `minimum_spanning_forest`, with the greatest total weight."""
    return _spanning_forest(G, *_ranked_edges(G, ignore_nan, maximum=True))


def minimum_spanning_forests(G, groups, *, ignore_nan=False):
    """A minimum spanning forest of each of many groups of an undirected graph's nodes.

    Parameters
    ----------
    G : Graph
    groups : Matrix
        A row for each group and a column for each node, with an entry, whatever its value,
        where the node is in the group. Groups may overlap.
    ignore_nan : bool
        Leave out edges whose weight is NaN, rather than raise ValueError.

    Returns
    -------
    group, source, target : arrays
        For each edge of each forest, the row of its group and the ids of its two nodes. A
        forest uses only edges between nodes of its group.
    """
    n = len(G)
    rows, cols, rank = _ranked_edges(G, ignore_nan)
    R = _symmetric(n, rows, cols, rank)
    group, node, _ = groups.to_coo(values=False)
    group, node = group.astype(np.int64), node.astype(np.int64)
    # Each node of each group is a member, a node of one graph in which the groups are apart.
    members = Matrix.from_coo(group, node, np.arange(len(node)), nrows=groups.nrows, ncols=n)
    sizes = np.bincount(group, minlength=groups.nrows)
    first = np.r_[0, np.cumsum(sizes)]
    pairs = np.r_[0, np.cumsum(sizes**2)]
    found = []
    start = 0
    while start < groups.nrows:
        # As many groups as have some millions of pairs of members, which bounds the memory.
        stop = max(start + 1, int(np.searchsorted(pairs, pairs[start] + 2**23, "right")) - 1)
        lo, hi = first[start], first[stop]
        count = hi - lo
        peers = members[group[lo:hi], :].new()
        picks = Matrix.from_coo(np.arange(count), node[lo:hi], True, nrows=count, ncols=n)
        ranks = any_second(picks @ R).new(mask=peers.S)
        us, _, rank = ranks.to_coo()
        vs = binary.second(ranks & peers).new().to_coo()[2] - lo
        once = us < vs
        us, vs = us[once].astype(np.int64), vs[once]
        chosen = _forest(us, vs, rank[once], count)
        us, vs = us[chosen] + lo, vs[chosen] + lo
        found.append((group[us], node[us], node[vs]))
        start = stop
    if not found:
        return tuple(np.empty((3, 0), np.int64))
    return tuple(np.concatenate(arrays) for arrays in zip(*found, strict=True))


def _symmetric(n, rows, cols, values):
    values = values if values is True else np.r_[values, values]
    return Matrix.from_coo(np.r_[rows, cols], np.r_[cols, rows], values, nrows=n, ncols=n)


def _spanning_forest(G, rows, cols, rank):
    chosen = _forest(rows, cols, rank, len(G))
    F = _symmetric(len(G), rows[chosen], cols[chosen], True)
    return G._A.dup(mask=F.S, name="spanning_forest")


def _ranked_edges(G, ignore_nan, *, maximum=False):
    """The two ends of each edge but self-loops, and its place in the order to prefer them."""
    rows, cols, weights = select.triu(G._A, 1).new().to_coo()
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
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    return rows, cols, rank


def _forest(rows, cols, rank, n):
    """The places of the edges `rows[i]`-`cols[i]` in the spanning forest of least `rank`.

    Boruvka's rounds: each component takes the edge of least rank that leaves it. The ranks of
    the edges within a component of the graph must differ, and then those edges close no cycle.
    """
    nodes = np.arange(n)
    label = nodes  # each node's component so far, named by one of its nodes
    live = np.arange(len(rows))  # the edges that may still join two components
    chosen = np.zeros(len(rows), bool)
    while True:
        a, b = label[rows[live]], label[cols[live]]
        crossing = a != b
        live, a, b = live[crossing], a[crossing], b[crossing]
        if len(live) == 0:
            return np.flatnonzero(chosen)
        ranks = rank[live]
        least = np.full(n, np.iinfo(np.int64).max)
        np.minimum.at(least, a, ranks)
        np.minimum.at(least, b, ranks)
        from_a = ranks == least[a]
        from_b = ranks == least[b]
        chosen[live[from_a | from_b]] = True
        parent = nodes.copy()
        parent[a[from_a]] = b[from_a]
        parent[b[from_b]] = a[from_b]
        # Two components that took the same edge point at each other; the lower becomes a root.
        root = (parent[parent] == nodes) & (nodes < parent)
        parent[root] = nodes[root]
        while not np.array_equal(above := parent[parent], parent):
            parent = above
        label = parent[label]
