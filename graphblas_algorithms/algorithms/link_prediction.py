from math import inf

import numpy as np
from graphblas import Matrix, Vector, binary
from graphblas.semiring import any_first, any_second, plus_first, plus_pair

from ._bfs import walk
from ._helpers import as_graph, as_ids, as_undirected_graph, axb_options, check_type
from .shortest_paths._distance_batches import distance_batches

__all__ = [
    "adamic_adar_index",
    "cn_soundarajan_hopcroft",
    "common_neighbor_centrality",
    "edges_within",
    "jaccard_coefficient",
    "preferential_attachment",
    "ra_index_soundarajan_hopcroft",
    "resource_allocation_index",
    "within_inter_cluster",
]

# Each function scores node pairs given by id: `u` and `v` are arrays of one length, or `u` is
# a single id scored against every id in `v`. The graph is read for its structure only. A score
# with a degree or a distance in it is defined for undirected graphs.


def _pairs(G, u, v):
    """`u` and `v` as arrays, of which `u` can be a single id. Raises IndexError for unknown ids."""
    u, v = as_ids(u), np.atleast_1d(as_ids(v))
    for ids in (u, v):
        # A negative one would count from the end
        if ids.size and not 0 <= ids.min() <= ids.max() < len(G):
            outside = ids.min() if ids.min() < 0 else ids.max()
            raise IndexError(f"{outside} is not the row number of one of the {len(G)} nodes")
    return u, v


def _row_sizes(G):
    """Each node's number of neighbors, itself included when it has a self-loop."""
    return G._cacheit("row_sizes", lambda: G.get_property("degrees+").to_dense(fill_value=0))


def _degrees(G):
    """Each node's degree, a self-loop counted twice."""

    def compute():
        rv = _row_sizes(G).copy()
        if G.get_property("has_self_edges"):
            rv[G.get_property("diag").to_coo(values=False)[0]] += 1
        return rv

    return G._cacheit("nx_degrees", compute)


def _inverse(G, name, func):
    """`1 / func(degree)` for each node with neighbors, as a Vector."""

    def compute():
        degrees = _degrees(G)
        ids = np.flatnonzero(degrees)
        with np.errstate(divide="ignore"):  # log(1) is 0
            return Vector.from_coo(ids, 1 / func(degrees[ids]), float, size=len(G))

    return G._cacheit(name, compute)


def _pair_sums(G, u, v, weights=None, *, A=None):
    """For each pair, the common neighbors of its nodes: how many, or their total weight.

    The pair's own nodes are not common neighbors unless `A`, an adjacency with the self-loops
    on its diagonal, is given in place of the one without them. A pair with none scores 0.
    """
    if A is None:
        A = G.get_property("offdiag")
    n = A.nrows
    if np.ndim(u) == 0:
        row = A[int(u), :].new()
        if G.is_directed():
            A = A.T  # from the neighbors to the nodes that point to them
        if weights is None:
            row = plus_pair(row @ A).new()
        else:
            row = plus_first(binary.second(row & weights) @ A).new()
        ids, values = row.to_coo()
        dense = np.zeros(n, values.dtype)
        dense[ids] = values
        return dense[v]
    if len(u) == 0:
        return np.zeros(0, np.int64 if weights is None else np.float64)
    # One product masked by the distinct pairs, so no other entry of A @ A.T is formed.
    size = np.uint64(n)
    keys = u.astype(np.uint64) * size + v.astype(np.uint64)
    distinct, inverse = np.unique(keys, return_inverse=True)
    rows, cols = np.divmod(distinct, size)
    P = Matrix.from_coo(rows, cols, True, nrows=n, ncols=n, name="pairs")
    if weights is None:
        C = Matrix(np.int64, n, n)
        C(P.S, **axb_options(P.S)) << plus_pair(A @ A.T)
    else:
        L = any_second(A @ weights.diag()).new()  # each neighbor's weight in its column
        C = Matrix(np.float64, n, n)
        C(P.S, **axb_options(P.S)) << plus_first(L @ A.T)
    rows, cols, values = C.to_coo()
    rv = np.zeros(len(distinct), values.dtype)
    rv[np.searchsorted(distinct, rows * size + cols)] = values
    return rv[inverse]


def _pair_distances(G, u, v):
    """The number of edges on a shortest path joining each pair, inf where none does."""
    n = len(G)
    if np.ndim(u) == 0:
        row = np.full(n, inf)
        ids, levels = walk(G, [int(u)])[0].to_coo()
        row[ids] = levels
        return row[v]
    rv = np.full(len(u), inf)
    if len(u) == 0:
        return rv
    # A breadth-first search from each distinct node at the end with fewer of them.
    if len(np.unique(v)) < len(np.unique(u)):
        u, v = v, u
    sources, source_index = np.unique(u, return_inverse=True)
    size = np.uint64(n)
    start = 0
    for _ids, D in distance_batches(G, G.list_to_keys(sources.tolist())):
        stop = start + D.nrows
        selected = np.flatnonzero((source_index >= start) & (source_index < stop))
        rows = (source_index[selected] - start).astype(np.uint64)
        keys = rows * size + v[selected].astype(np.uint64)
        distinct, inverse = np.unique(keys, return_inverse=True)
        rows, cols = np.divmod(distinct, size)
        P = Matrix.from_coo(rows, cols, True, nrows=D.nrows, ncols=n, name="pairs")
        E = Matrix(D.dtype, D.nrows, n)
        E(P.S) << D
        rows, cols, lengths = E.to_coo()
        found = np.full(len(distinct), inf)
        found[np.searchsorted(distinct, rows * size + cols)] = lengths
        rv[selected] = found[inverse]
        start = stop
    return rv


def jaccard_coefficient(G, u, v):
    """Shared neighbors over all neighbors of the two nodes; 0 where neither has any.

    In a directed graph the neighbors are the successors.
    """
    G = as_graph(G)
    u, v = _pairs(G, u, v)
    shared = _pair_sums(G, u, v)
    if G.get_property("has_self_edges"):
        # A self-loop makes a node its own neighbor, which the union counts.
        overlap = _pair_sums(G, u, v, A=G.get_property("A"))
    else:
        overlap = shared
    sizes = _row_sizes(G)
    union = sizes[u] + sizes[v] - overlap
    return np.divide(shared, union, out=np.zeros(len(shared)), where=union != 0)


def resource_allocation_index(G, u, v):
    """The sum of 1 / degree over the common neighbors."""
    G = as_undirected_graph(G)
    u, v = _pairs(G, u, v)
    return _pair_sums(G, u, v, _inverse(G, "inverse_degrees", np.asarray))


def adamic_adar_index(G, u, v):
    """The sum of 1 / log(degree) over the common neighbors; inf where one has degree 1."""
    G = as_undirected_graph(G)
    u, v = _pairs(G, u, v)
    return _pair_sums(G, u, v, _inverse(G, "inverse_log_degrees", np.log))


def preferential_attachment(G, u, v):
    """The product of the two degrees."""
    G = as_undirected_graph(G)
    u, v = _pairs(G, u, v)
    degrees = _degrees(G)
    return degrees[u] * degrees[v]


def common_neighbor_centrality(G, u, v, alpha=0.8):
    """`alpha` times the number of common neighbors plus `1 - alpha` times n over the distance.

    The number of common neighbors alone, as integers, when `alpha` is 1. A pair of one node
    has no meaningful score.
    """
    G = as_undirected_graph(G)
    u, v = _pairs(G, u, v)
    shared = _pair_sums(G, u, v)
    if alpha == 1:
        return shared
    distances = _pair_distances(G, u, v)
    with np.errstate(divide="ignore", invalid="ignore"):
        return alpha * shared + (1 - alpha) * len(G) / distances


def edges_within(G, groups):
    """The edges between two nodes of one group, as a Matrix. Self-loops are left out.

    `groups` is a Vector with a number for each node, which says what group it is in.
    """
    G = as_graph(G)
    A = G.get_property("offdiag")
    check_type(groups, "groups")
    D = groups.diag()
    same = binary.eq(any_first(D @ A) & any_second(A @ D)).new()
    return same.select("==", True).new(name="edges_within")


# In the next three, `within` is `edges_within` of the communities of the nodes.


def cn_soundarajan_hopcroft(G, u, v, within):
    """The number of common neighbors, where one in the same community as both counts twice.

    In a directed graph the neighbors are the successors.
    """
    G = as_graph(G)
    u, v = _pairs(G, u, v)
    check_type(within, "within", Matrix)
    return _pair_sums(G, u, v) + _pair_sums(G, u, v, A=within)


def ra_index_soundarajan_hopcroft(G, u, v, within):
    """The sum of 1 / degree over the common neighbors in the same community as both."""
    G = as_undirected_graph(G)
    u, v = _pairs(G, u, v)
    check_type(within, "within", Matrix)
    return _pair_sums(G, u, v, _inverse(G, "inverse_degrees", np.asarray), A=within)


def within_inter_cluster(G, u, v, within, delta=0.001):
    """The common neighbors in the same community as both, over the others plus `delta`.

    In a directed graph the neighbors are the successors.
    """
    G = as_graph(G)
    u, v = _pairs(G, u, v)
    check_type(within, "within", Matrix)
    inside = _pair_sums(G, u, v, A=within)
    return inside / (_pair_sums(G, u, v) - inside + delta)
