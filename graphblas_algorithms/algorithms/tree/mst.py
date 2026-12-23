import numpy as np
from graphblas import Matrix, Vector, binary, select
from graphblas.core.utils import output_type
from graphblas.semiring import any_second
from scipy.sparse import csr_array
from scipy.sparse.csgraph import breadth_first_order, connected_components

from .._helpers import as_set, as_undirected_graph, axb_options, check_argument, check_real
from ..community.community_utils import as_memberships
from ..components._labels import smallest_ids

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
    return _spanning_forest(G, *_ranked_edges(G, ignore_nan))


def maximum_spanning_forest(G, *, ignore_nan=False):
    """As `minimum_spanning_forest`, with the greatest total weight."""
    G = as_undirected_graph(G)
    return _spanning_forest(G, *_ranked_edges(G, ignore_nan, maximum=True))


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
    rows, cols, rank = _ranked_edges(G, ignore_nan)
    R = _symmetric(n, rows, cols, rank)
    group, node, _ = as_set(G, groups).to_coo(values=False)
    group, node = group.astype(np.int64), node.astype(np.int64)
    # Each node of each group is a member, a node of one graph in which the groups are apart.
    members = Matrix.from_coo(group, node, np.arange(len(node)), nrows=groups.nrows, ncols=n)
    sizes = np.bincount(group, minlength=groups.nrows)
    first = np.r_[0, np.cumsum(sizes)]
    # Small groups are searched together, by a mask with an entry for each pair of members. That
    # takes too much memory for a large group, which counts as past the limit to be left alone.
    limit = 2**21
    alone = sizes > 2**8
    cost = np.r_[0, np.cumsum(np.where(alone, limit + 1, sizes**2))]
    found = []
    start = 0
    while start < groups.nrows:
        stop = max(start + 1, int(np.searchsorted(cost, cost[start] + limit, "right")) - 1)
        lo, hi = first[start], first[stop]
        count = hi - lo
        ids = node[lo:hi]
        if alone[start]:
            us, vs, rank = select.triu(R[ids, ids].new()).new().to_coo()
            us, vs = us.astype(np.int64), vs.astype(np.int64)
        else:
            peers = members[group[lo:hi], :].new()
            picks = Matrix.from_coo(np.arange(count), ids, True, nrows=count, ncols=n)
            ranks = any_second(picks @ R).new(mask=peers.S, **axb_options(peers.S))
            us, _, rank = ranks.to_coo()
            vs = binary.second(ranks & peers).new().to_coo()[2] - lo
            once = us < vs
            us, vs, rank = us[once].astype(np.int64), vs[once], rank[once]
        chosen = _forest(us, vs, rank, count)
        found.append((us[chosen] + lo, vs[chosen] + lo))
        start = stop
    us, vs = np.hstack(found) if found else np.empty((2, 0), np.int64)
    parent = node[_parents(us, vs, len(node))]
    return Matrix.from_coo(
        group, node, parent, nrows=groups.nrows, ncols=n, name="minimum_spanning_forest_per_group"
    )


def _parents(us, vs, n):
    """Each node's parent in the forest of edges `us[i]`-`vs[i]`, a root being its own."""
    edges = csr_array((np.ones(len(us)), (us, vs)), shape=(n, n))
    count, number = connected_components(edges, directed=False)
    # A walk from an extra node, `n`, that is joined to the root of each tree
    rows, cols = np.r_[us, np.full(count, n)], np.r_[vs, smallest_ids(count, number)]
    joined = csr_array((np.ones(len(rows)), (rows, cols)), shape=(n + 1, n + 1))
    parent = breadth_first_order(joined, n, directed=False)[1][:n]
    return np.where(parent == n, np.arange(n), parent)


def _symmetric(n, rows, cols, values):
    values = values if values is True else np.r_[values, values]
    return Matrix.from_coo(np.r_[rows, cols], np.r_[cols, rows], values, nrows=n, ncols=n)


def _spanning_forest(G, rows, cols, rank):
    chosen = _forest(rows, cols, rank, len(G))
    F = _symmetric(len(G), rows[chosen], cols[chosen], True)
    return G.subgraph_of(G._A.dup(mask=F.S, name="spanning_forest"))


def _ranked_edges(G, ignore_nan, *, maximum=False):
    """The two ends of each edge but self-loops, and its place in the order to prefer them."""
    check_real(G._A, "The edge weights")
    rows, cols, weights = select.triu(G._A).new().to_coo()
    keep = rows != cols
    if weights.dtype.kind == "f" and (nan := np.isnan(weights)).any():
        if not ignore_nan:
            first = nan.argmax()
            u, v = G.list_to_keys([int(rows[first]), int(cols[first])])
            raise ValueError(
                f"NaN found as an edge weight. Edge {(u, v)}. ignore_nan=True leaves such edges out"
            )
        keep &= ~nan
    rows, cols, weights = rows[keep], cols[keep], weights[keep]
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
