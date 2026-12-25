"""Largest matchings, smallest covers, and assignments at the least cost."""

import numpy as np
from graphblas import Vector
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_array
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from .._chunks import check_dense
from .._helpers import as_graph, check_real
from ..exceptions import NotBipartite
from ..flow import _check_edge_count, _numbers_by_place
from .basic import _two_coloring

__all__ = [
    "maximum_matching",
    "minimum_edge_cover",
    "minimum_vertex_cover",
    "minimum_weight_full_matching",
]


def maximum_matching(G, nodes=None):
    """The most pairs of neighbors in a bipartite graph, with no node in two of them.

    Several matchings may have as many pairs, and this is any one of them. The weights and
    directions of edges do not matter; `minimum_weight_full_matching` looks at weights.

    Parameters
    ----------
    G : Graph
    nodes : list of labels or Vector, optional
        One side of the graph. Only the edges between these nodes and the others count then, so `G`
        need not be bipartite. By default the two sides are found, and NotBipartite is raised if
        there are none.

    Returns
    -------
    Vector
        At each node that is in a pair, the row number of the other one;
        `G.vector_to_dict(pairs, values_are_keys=True)` gives the labels.

    Examples
    --------
    Who does what, so that as much as possible gets done, if each does one thing at most?

    >>> import graphblas_algorithms as ga
    >>> who = ["ann", "ann", "bob", "cat", "cat"]
    >>> can = ["cook", "drive", "cook", "drive", "sing"]
    >>> G = ga.Graph.from_edges(who, can)
    >>> pairs = ga.bipartite.maximum_matching(G)
    >>> G.vector_to_dict(pairs, nodes=["ann", "bob", "cat"], values_are_keys=True)
    {'ann': 'drive', 'bob': 'cook', 'cat': 'sing'}
    """
    G = as_graph(G)
    top, bottom, _, is_top = edges_across(G, nodes)
    return _as_vector(_largest_matching(top, bottom, is_top), "maximum_matching")


def minimum_edge_cover(G, nodes=None):
    """The fewest edges of a bipartite graph such that every node is an end of one of them.

    The result is a Vector with the row number of a neighbor at each node: the edges are those
    from the nodes to these. There are as many as nodes less the pairs of a `maximum_matching`, and
    other covers may be as small. The arguments are those of `maximum_matching`. ValueError is
    raised if a node has no edge to the other side.

    Examples
    --------
    Everybody is to meet somebody from the other team whom they know. In how few meetings?

    >>> import graphblas_algorithms as ga
    >>> red, blue = ["ann", "ann", "ann", "bob", "cat"], ["dan", "eve", "fay", "fay", "fay"]
    >>> G = ga.Graph.from_edges(red, blue)
    >>> meets = G.vector_to_dict(ga.bipartite.minimum_edge_cover(G), values_are_keys=True)
    >>> sorted({tuple(sorted(pair)) for pair in meets.items()})
    [('ann', 'dan'), ('ann', 'eve'), ('bob', 'fay'), ('cat', 'fay')]
    """
    G = as_graph(G)
    top, bottom, _, is_top = edges_across(G, nodes)
    mate = _largest_matching(top, bottom, is_top)
    # A node without a partner gets any edge. That leads to one with a partner, or the two would be
    # one more pair.
    end = np.full(len(G), -1)
    end[top], end[bottom] = bottom, top
    end = np.where(mate >= 0, mate, end)
    if (end < 0).any():
        (node,) = G.list_to_keys([end.argmin()])
        raise ValueError(
            f"{node!r} has no edge to the other side, so no edges cover all nodes. Leave such "
            "nodes out: `isolates` finds those without any edge"
        )
    return _as_vector(end, "minimum_edge_cover")


def minimum_vertex_cover(G, nodes=None):
    """The fewest nodes of a bipartite graph such that every edge has one of them at an end.

    They are as many as the pairs of a `maximum_matching`, and the other nodes are a largest set
    without an edge between two of them. There may be other covers as small. The arguments are those
    of `maximum_matching`, and the result is a Vector with True at each node of the cover.

    Examples
    --------
    Each edge is a login that failed. What are the fewest users and machines that explain them all?

    >>> import graphblas_algorithms as ga
    >>> users = ["ann", "ann", "ann", "bob", "cat"]
    >>> machines = ["db", "mail", "web", "web", "web"]
    >>> G = ga.Graph.from_edges(users, machines)
    >>> sorted(G.vector_to_set(ga.bipartite.minimum_vertex_cover(G)))
    ['ann', 'web']
    """
    G = as_graph(G)
    top, bottom, _, is_top = edges_across(G, nodes)
    return cover_of(_largest_matching(top, bottom, is_top), top, bottom, is_top)


def minimum_weight_full_matching(G, nodes):
    """The matching with the least sum of weights among those that pair every node of one side.

    That is the side with fewer nodes: `nodes`, or the others. ValueError is raised if there is no
    such matching, or if a weight is NaN or -inf. An edge of weight inf counts as none. Weights may
    be negative, so with all of them negated this gives the largest sum. If edges go both ways
    between two nodes, the lower weight counts.

    For small graphs: it takes 8 bytes for each two nodes on different sides, or 0.8 GB for 10,000
    nodes on either side.

    Parameters
    ----------
    G : Graph
    nodes : list of labels or Vector
        One side of the graph. Only the edges between these nodes and the others count, so `G` need
        not be bipartite.

    Returns
    -------
    Vector
        At each node that is in a pair, the row number of the other one, as `maximum_matching` has.

    Examples
    --------
    Which driver goes to which customer, if all of them together are to drive the least?

    >>> import graphblas_algorithms as ga
    >>> drivers = ["ann", "ann", "bob", "bob"]
    >>> customers = ["north", "south", "north", "south"]
    >>> G = ga.Graph.from_edges(drivers, customers, [3, 4, 5, 9])
    >>> pairs = ga.bipartite.minimum_weight_full_matching(G, ["ann", "bob"])
    >>> G.vector_to_dict(pairs, nodes=["ann", "bob"], values_are_keys=True)
    {'ann': 'south', 'bob': 'north'}
    """
    G = as_graph(G)
    check_real(G._A, "The edge weights")
    top, bottom, weights, is_top = edges_across(G, nodes, weighted=True)
    if (np.isnan(weights) | (weights == -np.inf)).any():
        raise ValueError("The edge weights must not be NaN or -inf")
    rows, cols = np.flatnonzero(is_top), np.flatnonzero(~is_top)
    place = np.empty(len(G), np.int64)
    place[rows], place[cols] = np.arange(rows.size), np.arange(cols.size)
    check_dense(rows.size, cols.size)
    costs = np.full((rows.size, cols.size), np.inf)
    np.minimum.at(costs, (place[top], place[bottom]), weights)
    try:
        i, j = linear_sum_assignment(costs)
    except ValueError:
        raise ValueError(
            "Every matching leaves nodes of both sides alone. `bipartite.maximum_matching` finds "
            "the most pairs there can be"
        ) from None
    mate = np.full(len(G), -1)
    mate[rows[i]], mate[cols[j]] = cols[j], rows[i]
    return _as_vector(mate, "minimum_weight_full_matching")


def edges_across(G, nodes=None, *, weighted=False):
    """`(top, bottom, weights, is_top)`: the ends and weights of the edges between the two sides.

    `top` has the ends that are in `nodes`, which `is_top` says of each node.
    """
    if nodes is None:
        _, two_colorable, is_top = _two_coloring(G)
        if not two_colorable.all():
            raise NotBipartite("Graph is not bipartite.")
    else:
        is_top = np.zeros(len(G), bool)
        is_top[G.list_to_ids(nodes)] = True
    tails, heads, weights = G._A.to_coo(values=weighted)
    if G.is_directed():
        tails, heads = np.concatenate([tails, heads]), np.concatenate([heads, tails])
        weights = np.concatenate([weights, weights]) if weighted else None
    across = is_top[tails] & ~is_top[heads]
    return tails[across], heads[across], weights[across] if weighted else None, is_top


def _as_vector(mate, name):
    ids = np.flatnonzero(mate >= 0)
    return Vector.from_coo(ids, mate[ids], size=mate.size, name=name)


def _network(rows, cols, n):
    """The graph of these edges, as the functions of SciPy take it."""
    _check_edge_count(len(rows))
    ones = np.ones(len(rows), np.int32)
    return csr_array((ones, (rows.astype(np.int32), cols.astype(np.int32))), shape=(n, n))


def _largest_matching(top, bottom, is_top):
    """The partner of each node, or -1.

    `scipy.sparse.csgraph.maximum_bipartite_matching` can take practically forever for some hundred
    nodes. The time of a flow of ones is bounded by the edges times the square root of the nodes.
    """
    n = is_top.size
    source, target = n, n + 1
    number = _numbers_by_place(top, bottom, n)
    node = np.empty(n, np.int64)
    node[number] = np.arange(n)
    first, last = number[is_top], number[~is_top]
    rows = np.concatenate([number[top], np.full(first.size, source), last])
    cols = np.concatenate([number[bottom], first, np.full(last.size, target)])
    flow = maximum_flow(_network(rows, cols, n + 2), source, target).flow.tocoo()
    pairs = (flow.data > 0) & (flow.row < n) & (flow.col < n)
    top, bottom = node[flow.row[pairs]], node[flow.col[pairs]]
    mate = np.full(n, -1)
    mate[top], mate[bottom] = bottom, top
    return mate


def cover_of(mate, top, bottom, is_top):
    """The cover that Konig's theorem makes of a matching: a smallest one, if that is largest.

    `mate` has the partner of each node, or -1. Walk from the top nodes without a partner, down
    along any edge and up along the pairs. The cover is the top nodes that are not reached and the
    bottom nodes that are.
    """
    n = start = is_top.size
    alone = np.flatnonzero(is_top & (mate < 0))
    paired = np.flatnonzero(~is_top & (mate >= 0))
    rows = np.concatenate([top, np.full(alone.size, start), paired])
    cols = np.concatenate([bottom, alone, mate[paired]])
    is_reached = np.zeros(n + 1, bool)
    order = breadth_first_order(_network(rows, cols, n + 1), start, return_predecessors=False)
    is_reached[order] = True
    ids = np.flatnonzero(is_reached[:n] != is_top)
    return Vector.from_coo(ids, True, size=n, name="minimum_vertex_cover")
