import numpy as np
from graphblas import Matrix, Vector, select
from graphblas.core.utils import output_type
from graphblas.semiring import any_second
from scipy.sparse import csr_array

from .._chunks import split_by_cost
from .._helpers import (
    as_memberships,
    as_set,
    as_undirected_graph,
    axb_options,
    check_argument,
    check_real,
    rowwise,
)
from ..components._labels import spanning_walk

__all__ = [
    "maximum_spanning_forest",
    "minimum_spanning_forest",
    "minimum_spanning_forest_per_group",
]


def minimum_spanning_forest(G, *, ignore_nan=False):
    """The edges of least total weight that connect all that an undirected graph connects.

    Returns the graph of those edges, with their weights and all nodes of `G`. It is a tree if the
    graph is connected, and otherwise a tree for each component. Where weights tie there can be
    other forests of the same total.

    Raises ValueError if a weight is NaN, unless `ignore_nan`, which leaves such edges out.

    Examples
    --------
    The cheapest cables that connect everything, by name:

    >>> import graphblas_algorithms as ga
    >>> one, other, cost = ["home", "home", "shed"], ["barn", "shed", "barn"], [9, 2, 3]
    >>> cables = ga.Graph.from_edges(one, other, cost)
    >>> forest = ga.minimum_spanning_forest(cables)
    >>> for a, b, weight in zip(*forest.to_edges()):
    ...     print(a, b, weight)
    home shed 2
    barn shed 3
    """
    G = as_undirected_graph(G)
    return _spanning_forest(G, *_edges(G, ignore_nan))


def maximum_spanning_forest(G, *, ignore_nan=False):
    """As `minimum_spanning_forest`, with the greatest total weight."""
    G = as_undirected_graph(G)
    rows, cols, weights = _edges(G, ignore_nan)
    # Turned around without overflow: `~5` is -6, and as a uint8 250
    return _spanning_forest(G, rows, cols, -weights if weights.dtype.kind == "f" else ~weights)


def minimum_spanning_forest_per_group(G, groups, *, ignore_nan=False):
    """A minimum spanning forest of each of many groups of an undirected graph's nodes.

    Parameters
    ----------
    G : Graph
    groups : Matrix or Vector
        A row for each group and a column for each node, with an entry where the node is in the
        group; in a BOOL Matrix, False means not in the group. Groups may overlap. Or a Vector with
        the label of each node's group, such as `label_propagation` or `component_labels` returns.
        The groups are then in the order of their labels, as in `contract`.
    ignore_nan : bool
        Leave out edges whose weight is NaN, rather than raise ValueError.

    Returns
    -------
    Matrix
        The forest of group `i` is row `i`, as each node's parent, given by its row number. A tree
        hangs from its node of smallest row number, which is its own parent. The other entries are
        the edges, all between nodes of the group:
        `group, node, parent = forests.to_coo(); edges = node != parent`. `G.list_to_keys(node)`
        gives the labels.
    """
    G = as_undirected_graph(G)
    n = len(G)
    if output_type(groups) is Vector:
        groups = as_memberships(G, groups).T.new()
    check_argument(G, groups, "groups", Matrix)
    A = _symmetric(n, *_edges(G, ignore_nan))
    group, node, _ = rowwise(as_set(G, groups, many=True)).to_coo(values=False)
    group, node = group.astype(np.int64), node.astype(np.int64)
    # Each node of each group is a member, a node of one graph in which the groups are apart.
    members = Matrix.from_coo(group, node, np.arange(len(node)), nrows=groups.nrows, ncols=n)
    sizes = np.bincount(group, minlength=groups.nrows)
    first = np.r_[0, np.cumsum(sizes)]
    # Small groups are searched together, by a mask with an entry for each pair of members. That
    # takes too much memory for a large group, which counts as past the limit to be left alone.
    limit = 2**21
    alone = sizes > 2**8
    found = []
    for start, stop in split_by_cost(np.where(alone, limit + 1, sizes**2), limit):
        lo, hi = first[start], first[stop]
        count = hi - lo
        ids = node[lo:hi]
        if alone[start]:
            us, vs, cost = rowwise(select.triu(A[ids, ids].new()).new()).to_coo()
            us, vs = us.astype(np.int64), vs.astype(np.int64)
        else:
            peers = members[group[lo:hi], :].new()
            picks = Matrix.from_coo(np.arange(count), ids, True, nrows=count, ncols=n)
            costs = any_second(picks @ A).new(mask=peers.S, **axb_options(peers.S))
            us, _, cost = rowwise(costs).to_coo()
            vs = rowwise(peers.dup(mask=costs.S)).to_coo()[2] - lo
            once = us < vs
            us, vs, cost = us[once].astype(np.int64), vs[once], cost[once]
        chosen = _forest(us, vs, cost, count)
        found.append((us[chosen] + lo, vs[chosen] + lo))
    us, vs = np.hstack(found) if found else np.empty((2, 0), np.int64)
    parent = node[_parents(us, vs, len(node))]
    return Matrix.from_coo(
        group, node, parent, nrows=groups.nrows, ncols=n, name="minimum_spanning_forest_per_group"
    )


def _parents(us, vs, n):
    """Each node's parent in the forest of edges `us[i]`-`vs[i]`, a root being its own."""
    ones = np.ones(2 * len(us))
    edges = csr_array((ones, (np.r_[us, vs], np.r_[vs, us])), shape=(n, n))
    parent = spanning_walk(edges.indptr, edges.indices)[1][:n]
    return np.where(parent == n, np.arange(n), parent)


def _symmetric(n, rows, cols, values):
    values = values if values is True else np.r_[values, values]
    return Matrix.from_coo(np.r_[rows, cols], np.r_[cols, rows], values, nrows=n, ncols=n)


def _spanning_forest(G, rows, cols, cost):
    chosen = _forest(rows, cols, cost, len(G))
    F = _symmetric(len(G), rows[chosen], cols[chosen], True)
    return G.subgraph_of(G._A.dup(mask=F.S, name="spanning_forest"))


def _edges(G, ignore_nan):
    """The two ends of each edge but self-loops, in node order, and its weight."""
    check_real(G._A, "The edge weights")
    rows, cols, weights = rowwise(select.triu(G._A).new()).to_coo()
    keep = rows != cols
    if weights.dtype.kind == "f" and (nan := np.isnan(weights)).any():
        if not ignore_nan:
            first = nan.argmax()
            u, v = G.list_to_keys([int(rows[first]), int(cols[first])])
            raise ValueError(
                f"NaN found as an edge weight. Edge {(u, v)}. ignore_nan=True leaves such edges out"
            )
        keep &= ~nan
    if not keep.all():
        rows, cols, weights = rows[keep], cols[keep], weights[keep]
    return rows.astype(np.int64), cols.astype(np.int64), weights


def _forest(a, b, cost, n):
    """The places of the edges `a[i]`-`b[i]` in the spanning forest of least `cost`.

    No edge may be a self-loop. Of equal costs the first is taken, on every machine.
    """
    places = np.arange(len(a))
    if len(a) and cost.min() == cost.max():
        cost = places  # the same order, in which fewer edges are the cheapest
    chosen = []
    while len(a) > max(2 * n, 2**13):  # with fewer edges the extra steps cost more than they save
        # First a forest of the light edges. Few of the others still join two of its trees.
        some = np.sort(cost[:: len(cost) // 2**12 or 1])
        light = cost <= some[int(len(some) * max(n / len(a), 1 / 8))]
        ids = np.flatnonzero(light)
        found, tree, n = _rounds(a[ids], b[ids], cost[ids], n)
        chosen.append(places[ids[found]])
        ids = np.flatnonzero(~light)
        a, b = tree[a[ids]], tree[b[ids]]
        apart = np.flatnonzero(a != b)
        ids = ids[apart]
        a, b, cost, places = a[apart], b[apart], cost[ids], places[ids]
    found, _, _ = _rounds(a, b, cost, n)
    return np.concatenate([*chosen, places[found]])


def _rounds(a, b, cost, n):
    """As `_forest`, by Boruvka's rounds: each tree takes the cheapest edge that leaves it.

    Also returns a number for the tree of each node, and how many trees there are.
    """
    places = np.arange(len(a))
    chosen = [places[:0]]
    steps = []
    most = np.inf if cost.dtype.kind == "f" else np.iinfo(cost.dtype).max
    while len(a):
        least = np.full(n, most, cost.dtype)
        np.minimum.at(least, a, cost)
        np.minimum.at(least, b, cost)
        # The first of equal edges, or some trees could close a cycle
        edge = np.full(n, len(a))
        for ends in [a, b]:
            ids = np.flatnonzero(cost == least[ends])
            np.minimum.at(edge, ends[ids], ids)
        trees = np.flatnonzero(edge < len(a))
        edge_of = edge[trees]
        nodes = np.arange(n)
        parent = nodes.copy()
        parent[trees] = other = a[edge_of] + b[edge_of] - trees
        # Two trees that took the same edge point at each other; the lower becomes a root.
        twice = edge[other] == edge_of
        lower = trees < other
        roots = trees[twice & lower]
        parent[roots] = roots
        chosen.append(places[edge_of[~twice | lower]])
        while not np.array_equal(above := parent[parent], parent):
            parent = above
        # Numbered anew, so that the next round is as small as what is left
        root = parent == nodes
        step = (np.cumsum(root) - 1)[parent]
        steps.append(step)
        n = np.count_nonzero(root)
        a, b = step[a], step[b]
        apart = np.flatnonzero(a != b)
        a, b, cost, places = a[apart], b[apart], cost[apart], places[apart]
    tree = np.arange(n)
    for step in reversed(steps):
        tree = tree[step]
    return np.concatenate(chosen), tree, n
