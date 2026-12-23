from collections import defaultdict

import numpy as np
from graphblas import Vector
from graphblas.semiring import any_pair
from scipy.sparse import csr_array
from scipy.sparse.csgraph import breadth_first_order

from ._helpers import as_graph, scipy_graph
from .boundary import edge_boundary
from .exceptions import PointlessConcept
from .flow import _check_edge_count, _end_ids, _reached, _scipy_flow

__all__ = [
    "edge_connectivity",
    "edge_disjoint_paths",
    "minimum_edge_cut",
    "minimum_node_cut",
    "node_connectivity",
    "node_disjoint_paths",
]


def edge_connectivity(G, source=None, target=None):
    """The least number of edges to remove so that `source` no longer reaches `target`.

    It is also how many paths from `source` to `target` can go without a common edge. Without the
    two nodes, it is the least number after which some node no longer reaches some other: 0 if that
    is so already, and for a single node. Weights and self-loops do not count.

    Raises PointlessConcept if the graph has no nodes.
    """
    G = as_graph(G)
    if _is_pair(source, target):
        return _flow_of_ones(G, source, target, by_nodes=False)[0]
    return _weakest_place(G, by_nodes=False)[0]


def node_connectivity(G, source=None, target=None):
    """The least number of nodes to remove so that `source` no longer reaches `target`.

    It is also how many paths from `source` to `target` can go without another common node. An edge
    from one to the other is such a path, and counts as one more. Without the two nodes, it is the
    least number after which some node no longer reaches some other: 0 if that is so already, and
    one less than there are nodes if every node has an edge to every other. Weights and self-loops
    do not count.

    Raises PointlessConcept if the graph has no nodes.

    Notes
    -----
    Without `source` and `target` it can take minutes for 10,000 nodes. The time grows with the
    square of the smallest degree, and is long for a narrow ring, in which each node has edges to
    the nearest few.
    """
    G = as_graph(G)
    if _is_pair(source, target):
        return _flow_of_ones(G, source, target, by_nodes=True)[0]
    return _weakest_place(G, by_nodes=True)[0]


def minimum_edge_cut(G, source=None, target=None):
    """The fewest edges to remove so that `source` no longer reaches `target`, as a Matrix.

    An edge of an undirected graph appears once, with its end on the side of `source` as its row.
    Without the two nodes, these are the fewest edges to remove so that some node no longer reaches
    some other. There may be other sets of as few edges. There are `edge_connectivity` of them.

    Raises PointlessConcept if the graph has no nodes.
    """
    G = as_graph(G)
    if _is_pair(source, target):
        _, ones, flow, start = _flow_of_ones(G, source, target, by_nodes=False)
        side = _reached((ones - flow).tocsr(), start)
    else:
        _, side, is_forward = _weakest_place(G, by_nodes=False)
        if not is_forward:
            side = ~side
    return edge_boundary(G, _as_vector(side), weighted=False)


def minimum_node_cut(G, source=None, target=None):
    """The fewest nodes to remove so that `source` no longer reaches `target`, as a boolean Vector.

    Without the two nodes, these are the fewest to remove so that some node no longer reaches some
    other; if every node has an edge to every other, they are all nodes but one. There may be other
    sets of as few nodes. There are `node_connectivity` of them.

    Raises ValueError if an edge goes from `source` to `target`, as no nodes are in between, and
    PointlessConcept if the graph has no nodes. It takes as long as `node_connectivity`.
    """
    G = as_graph(G)
    is_forward = True
    if _is_pair(source, target):
        source_id, target_id = _end_ids(G, source, target)
        if G._A.get(source_id, target_id) is not None:
            raise ValueError(f"An edge goes from {source!r} to {target!r}: no nodes separate them")
        _, ones, flow, start = _flow_of_ones(G, source, target, by_nodes=True)
        side = _reached((ones - flow).tocsr(), start)[len(G) :]
    else:
        _, side, is_forward = _weakest_place(G, by_nodes=True)
    side = _as_vector(side)
    A = G._A.T if is_forward else G._A
    return any_pair[bool](A @ side).new(mask=~side.S, name="minimum_node_cut")


def edge_disjoint_paths(G, source, target):
    """As many paths from `source` to `target` as can be without a common edge.

    The result is a list of paths, each a list of labels, and is empty if there is no path. Others
    may be as many. Their number is `edge_connectivity(G, source, target)`. Weights are not read,
    so the paths need not be short.
    """
    G = as_graph(G)
    value, _, flow, start = _flow_of_ones(G, source, target, by_nodes=False)
    paths = _follow(flow, value, start, G._key_to_id[target])
    return [G.list_to_keys(path) for path in paths]


def node_disjoint_paths(G, source, target):
    """As many paths from `source` to `target` as can be without another common node.

    The result is a list of paths, each a list of labels, and is empty if there is no path. Others
    may be as many. Their number is `node_connectivity(G, source, target)`. Weights are not read,
    so the paths need not be short.
    """
    G = as_graph(G)
    value, _, flow, start = _flow_of_ones(G, source, target, by_nodes=True)
    target_id = G._key_to_id[target]
    n = len(G)
    paths = _follow(flow, value, start, target_id)
    # Of the two halves of each node, keep the one that the path leaves
    return [G.list_to_keys([i - n for i in path if i >= n] + [target_id]) for path in paths]


def _is_pair(source, target):
    if (source is None) != (target is None):
        raise ValueError("Give both `source` and `target`, or neither")
    return source is not None


def _as_vector(is_in):
    return Vector.from_coo(np.flatnonzero(is_in), True, size=len(is_in))


def _halves(indptr, indices):
    """CSR arrays of a graph in which paths without a common edge have no common node in this one.

    Node `i` becomes two, with an edge from the first to the second: the edges into it end at `i`,
    and those out of it start at `n + i`.
    """
    n = len(indptr) - 1
    ids = np.arange(n)
    # NumPy would make floats of their unsigned integers together with others
    indptr, indices = indptr.astype(np.int64), indices.astype(np.int64)
    return np.append(ids, indptr + n), np.append(ids + n, indices)


def _flow_of_ones(G, source, target, *, by_nodes):
    """`(value, capacities, flow, start)`, with a capacity of 1 for each edge, or for each node."""
    start, end = _end_ids(G, source, target)
    A = G.get_property("offdiag")
    _check_edge_count(A.nvals + (A.nrows if by_nodes else 0))
    indptr, indices, _ = A.to_csr()
    if by_nodes:
        indptr, indices = _halves(indptr, indices)
        start += len(G)
    n = len(indptr) - 1
    ones = np.ones(len(indices), np.int32)
    ones = csr_array((ones, indices.astype(np.int32), indptr.astype(np.int32)), shape=(n, n))
    is_symmetric = not (by_nodes or G.is_directed())
    value, flow = _scipy_flow(ones, start, end, is_symmetric=is_symmetric)
    return value, ones, flow, start


def _follow(flow, count, start, end):
    """Yield the `count` paths from `start` to `end` that a flow of ones is made of."""
    flow = flow.tocoo()
    is_along = flow.data > 0
    onward = defaultdict(list)
    for u, v in zip(flow.row[is_along].tolist(), flow.col[is_along].tolist(), strict=True):
        onward[u].append(v)
    for _ in range(count):
        path = [start]
        place = {start: 0}
        while path[-1] != end:
            node = onward[path[-1]].pop()
            if node in place:  # the path does without this loop
                for passed in path[place[node] + 1 :]:
                    del place[passed]
                del path[place[node] + 1 :]
            else:
                place[node] = len(path)
                path.append(node)
        yield path


def _weakest_place(G, *, by_nodes):
    """`(value, side, is_forward)` of a cut with the fewest edges, or nodes, in the whole graph.

    `side` is a boolean array, the nodes on one side. The cut is what the edges out of `side` lead
    through or, unless `is_forward`, the edges into it.

    A set of nodes that no smaller cut divides grows until it has all nodes. A node joins if it has
    as many disjoint paths into the set as the best cut so far has edges or nodes. If it has fewer,
    what blocks more is a better cut. With as many edges into the set, it joins without a search.
    """
    n = len(G)
    if n == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    A = G.get_property("offdiag")
    out = A.to_csr()[:2]
    if G.is_directed():
        into = A.to_csc()[:2]
        ways = [(out, into, True), (into, out, False)]
    else:
        ways = [(out, out, True)]

    # To cut off one node is a start
    degrees = [np.diff(along[0].astype(np.int64)) for along, _, _ in ways]
    way = int(np.argmin([degree.min() for degree in degrees]))
    node = int(degrees[way].argmin())
    best = int(degrees[way][node])
    side = np.arange(n) == node
    is_forward = ways[way][2]
    orders = []
    for _, against, forward in ways:
        order = breadth_first_order(scipy_graph(*against), node, return_predecessors=False)
        if len(order) < n:
            side = np.ones(n, bool)
            side[order] = False
            return 0, side, forward
        orders.append(order.tolist())

    # In what follows a search leaves a node from `half + node`
    half = n if by_nodes else 0
    graphs = []
    for along, against, _ in ways:
        starts, heads = _halves(*along) if by_nodes else along
        graphs.append((starts.tolist(), heads.tolist(), against[0].tolist(), against[1].tolist()))

    first = [node]
    if by_nodes:
        # Fewer than `best` nodes cannot cover a set of `best`. No smaller cut may divide those.
        indptr, indices = ways[way][0]
        first += indices[indptr[node] : indptr[node + 1]][: best - 1].tolist()
        starts, heads, back_starts, tails = graphs[0]
        for i, y in enumerate(first):
            before_y = set(tails[back_starts[y] : back_starts[y + 1]])
            is_end = bytearray(half + n)
            for j in before_y:
                is_end[half + j] = 1
            for x in first if G.is_directed() else first[:i]:
                if x == y or x in before_y:
                    continue
                after_x = heads[starts[half + x] : starts[half + x + 1]]
                if len(before_y.intersection(after_x)) >= best:  # a path through each
                    continue
                count, reached = _disjoint_paths(starts, heads, half + x, is_end, best)
                if count < best:
                    best = count
                    side = _is_reached(reached, half, n)
                    is_forward = True

    for graph, order, (_, _, forward) in zip(graphs, orders, ways, strict=True):
        count, reached = _grow(graph, first, order, best, half)
        if count < best:
            best = count
            side = _is_reached(reached, half, n)
            is_forward = forward
    return best, side, is_forward


def _grow(graph, first, order, best, half):
    """Grow the set `first`, which no cut smaller than `best` divides, to all nodes, in `order`.

    Returns `(best, reached)` of the smallest cut met on the way. `reached` is None if there is none
    smaller than `best`.
    """
    starts, heads, back_starts, tails = graph
    n = len(order)
    reached = None
    inside = bytearray(half + n)
    ties = [0] * n  # how many edges of each node lead into the set

    def join(nodes):
        for i in nodes:
            inside[half + i] = 1
        for i in nodes:  # it grows
            for j in tails[back_starts[i] : back_starts[i + 1]]:
                ties[j] += 1
                if ties[j] >= best and not inside[half + j]:
                    inside[half + j] = 1
                    nodes.append(j)

    join(first.copy())
    for i in order:
        # A cut with fewer edges than each node has leaves some node on either side without an edge
        # in it. So if one divides the set from other nodes, one of those has no edge into the set.
        if inside[half + i] or (ties[i] and not half):
            continue
        count, reaches = _disjoint_paths(starts, heads, half + i, inside, best)
        if count < best:
            best, reached = count, reaches
        join([i])
    return best, reached


def _is_reached(reached, half, n):
    ids = np.fromiter(reached, np.int64, len(reached)) - half
    is_reached = np.zeros(n, bool)
    is_reached[ids[ids >= 0]] = True
    return is_reached


def _disjoint_paths(starts, heads, start, is_end, most):
    """How many paths without a common edge, up to `most`, go from `start` to where `is_end`.

    If there are fewer, the second result has the nodes that `start` still reaches: as many edges as
    there are paths lead out of those. SciPy's flow would begin by reading the whole graph, and here
    most paths are short.
    """
    used = set()
    back = defaultdict(list)  # the used edges, by where they lead to
    count = 0
    while count < most:
        last_edges, before = _shortest_paths(starts, heads, start, is_end, most - count, used, back)
        if not last_edges:
            return count, before
        count += len(last_edges)
        for u, v in last_edges:
            while u is not None:
                if (v, u) in used:  # this path and an earlier one swap what follows
                    used.remove((v, u))
                    back[u].remove(v)
                else:
                    used.add((u, v))
                    back[v].append(u)
                u, v = before[u], u
    return count, None


def _shortest_paths(starts, heads, start, is_end, most, used, back):
    """The last edges of up to `most` shortest paths, each with a first step of its own.

    So they have no common edge. The second result is the node before each one that was reached.
    """
    before = {start: None}
    first_step = {}
    last_edges = {}  # by first step
    level = [start]
    while level and not last_edges:
        following = []
        for u in level:
            step = first_step.get(u)
            if step in last_edges:
                continue
            neighbors = heads[starts[u] : starts[u + 1]]
            if u in back:
                neighbors += back[u]
            for v in neighbors:
                if v in before or (u, v) in used:
                    continue
                if is_end[v]:
                    last_edges[v if step is None else step] = u, v
                    if len(last_edges) == most:
                        return last_edges.values(), before
                    if step is not None:
                        break
                else:
                    before[v] = u
                    first_step[v] = v if step is None else step
                    following.append(v)
        level = following
    return last_edges.values(), before
