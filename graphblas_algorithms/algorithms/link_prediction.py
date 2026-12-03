from collections import namedtuple
from math import inf, log

import numpy as np
from graphblas import Matrix, Vector, binary, dtypes
from graphblas.semiring import any_second, plus_first, plus_pair

from ._bfs import _bfs_level
from .shortest_paths._distance_batches import distance_batches

__all__ = [
    "Communities",
    "adamic_adar_index",
    "cn_soundarajan_hopcroft",
    "common_neighbor_centrality",
    "communities",
    "community_misses",
    "jaccard_coefficient",
    "missing_common_neighbor",
    "missing_neighbors",
    "preferential_attachment",
    "ra_index_soundarajan_hopcroft",
    "resource_allocation_index",
    "same_community",
    "within_inter_cluster",
]

# Each function scores node pairs given by id: `u` and `v` are arrays of one length, or `u` is
# a single id scored against every id in `v`. The graph is undirected and read for its
# structure only.


def _row_sizes(G):
    """Each node's number of neighbors, itself included when it has a self-loop."""

    def compute():
        rv = np.zeros(len(G), np.int64)
        ids, counts = G.get_property("degrees+").to_coo()
        rv[ids] = counts
        return rv

    return G._cacheit("row_sizes", compute)


def _degrees(G):
    """Each node's degree, a self-loop counted twice as NetworkX counts it."""

    def compute():
        rv = _row_sizes(G).copy()
        if G.get_property("has_self_edges"):
            rv[G.get_property("diag").to_coo(values=False)[0]] += 1
        return rv

    return G._cacheit("nx_degrees", compute)


def _neighbor_weights(G, kind):
    """What each node adds to a sum over common neighbors, as a Vector."""

    def compute():
        degrees = _degrees(G)
        ids = np.flatnonzero(degrees)
        if kind == "resource_allocation":
            values = 1 / degrees[ids]
        else:
            # `math.log`, as NetworkX takes, so that a single term matches it exactly. A node
            # with one neighbor gets inf where NetworkX divides by log(1) = 0.
            distinct, inverse = np.unique(degrees[ids], return_inverse=True)
            values = np.array([inf if d == 1 else 1 / log(d) for d in distinct.tolist()])
            values = values[inverse]
        return Vector.from_coo(ids, values, size=len(G))

    return G._cacheit(f"{kind}_weights", compute)


def _pair_sums(G, u, v, weights=None, *, A=None):
    """For each pair, the common neighbors of its nodes: how many, or their total weight.

    The pair's own nodes are not common neighbors unless `A`, an adjacency with the self-loops
    on its diagonal, is given in place of the one without them; another symmetric `A`, such as
    the edges within communities, counts the neighbors common along its edges. A pair with
    none scores 0.
    """
    if A is None:
        A = G.get_property("offdiag")
    n = A.nrows
    if np.ndim(u) == 0:
        row = A[int(u), :].new()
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
        C(P.S) << plus_pair(A @ A.T)
    else:
        L = any_second(A @ weights.diag()).new()  # each neighbor's weight in its column
        C = Matrix(np.float64, n, n)
        C(P.S) << plus_first(L @ A.T)
    rows, cols, values = C.to_coo()
    rv = np.zeros(len(distinct), values.dtype)
    rv[np.searchsorted(distinct, rows * size + cols)] = values
    return rv[inverse]


def _pair_distances(G, u, v):
    """The number of edges on a shortest path joining each pair, inf where none does."""
    n = len(G)
    if np.ndim(u) == 0:
        row = np.full(n, inf)
        ids, levels = _bfs_level(G, G.id_to_key[int(u)]).to_coo()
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
    """Shared neighbors over all neighbors of the two nodes; NaN where neither has any."""
    shared = _pair_sums(G, u, v)
    if G.get_property("has_self_edges"):
        # A self-loop makes a node its own neighbor, which the union counts.
        overlap = _pair_sums(G, u, v, A=G.get_property("A"))
    else:
        overlap = shared
    sizes = _row_sizes(G)
    union = sizes[u] + sizes[v] - overlap
    with np.errstate(divide="ignore", invalid="ignore"):
        return shared / union


def resource_allocation_index(G, u, v):
    """The sum of 1 / degree over the common neighbors; 0 where there are none."""
    return _pair_sums(G, u, v, _neighbor_weights(G, "resource_allocation"))


def adamic_adar_index(G, u, v):
    """The sum of 1 / log(degree) over the common neighbors; inf where one has degree 1."""
    return _pair_sums(G, u, v, _neighbor_weights(G, "adamic_adar"))


def preferential_attachment(G, u, v):
    degrees = _degrees(G)
    return degrees[u] * degrees[v]


def common_neighbor_centrality(G, u, v, alpha=0.8):
    """`alpha` times the number of common neighbors plus `1 - alpha` times n over the distance.

    The number of common neighbors alone, as integers, when `alpha` is 1. A pair of one node
    has no meaningful score.
    """
    shared = _pair_sums(G, u, v)
    if alpha == 1:
        return shared
    distances = _pair_distances(G, u, v)
    # NetworkX's order of operations, so that the result matches it to the last bit.
    with np.errstate(divide="ignore", invalid="ignore"):
        return alpha * shared + (1 - alpha) * len(G) / distances


# `codes`: each node's community by id, as a number: two nodes have equal numbers >= 0 when
# NetworkX takes their values as equal, -1 marks a node without the attribute, and -2 a value
# equal to nothing, itself included (NaN).
# `same`: the edges, self-loops left out, whose two ends have one community.
# `missing`: a Vector of 1.0 at each node without the attribute, or None when every node has it.
Communities = namedtuple("Communities", ["codes", "same", "missing"])


def communities(G, codes):
    """The `Communities` of the undirected `G` whose nodes have the community `codes`."""
    n = len(G)
    rows, cols, _ = G.get_property("offdiag").to_coo(values=False)
    held = codes[rows]
    keep = (held == codes[cols]) & (held >= 0)
    same = Matrix.from_coo(rows[keep], cols[keep], 1, dtype=dtypes.INT64, nrows=n, ncols=n)
    ids = np.flatnonzero(codes == -1)
    missing = Vector.from_coo(ids, 1.0, size=n) if ids.size else None
    return Communities(codes, same, missing)


def cn_soundarajan_hopcroft(G, u, v, communities):
    """The common neighbors, those in the pair's community counted twice."""
    return _pair_sums(G, u, v) + _pair_sums(G, u, v, A=communities.same)


def ra_index_soundarajan_hopcroft(G, u, v, communities):
    """The sum of 1 / degree over the common neighbors in the pair's community; 0 for none.

    A pair of two communities has no common neighbor in both.
    """
    return _pair_sums(G, u, v, _neighbor_weights(G, "resource_allocation"), A=communities.same)


def within_inter_cluster(G, u, v, communities, delta):
    """Common neighbors in the pair's community over those outside it plus `delta`.

    The counts are exact, and one addition and one division in float64 are NetworkX's, so the
    ratio is NetworkX's to the last bit; where the pair's nodes are not of one community,
    NetworkX gives 0 instead.
    """
    within = _pair_sums(G, u, v, A=communities.same)
    inter = _pair_sums(G, u, v) - within
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return within / (inter + delta)


def same_community(communities, u, v):
    """Whether NetworkX takes the communities of each pair's nodes as equal."""
    codes = communities.codes
    held = codes[u]
    return (held == codes[v]) & (held >= 0)


def community_misses(G, u, v, communities):
    """Where scoring each pair meets a node without a community, which NetworkX raises on.

    0 where it meets none, -1 where `u` has none, -2 where `v` has none and `u` has one, and
    otherwise, for a pair of one community, the number of its common neighbors without one,
    each of which NetworkX looks up. None when every node has a community.
    """
    if communities.missing is None:
        return None
    codes = communities.codes
    shared = _pair_sums(G, u, v, communities.missing).astype(np.int64)
    misses = np.where(same_community(communities, u, v), shared, 0)
    misses = np.where(codes[v] == -1, -2, misses)
    return np.where(codes[u] == -1, -1, misses)


def missing_neighbors(G, communities):
    """How many neighbors without a community each node with one has, by id."""
    rv = np.zeros(len(G), np.int64)
    if communities.missing is not None:
        ids, counts = plus_pair(G.get_property("offdiag") @ communities.missing).new().to_coo()
        rv[ids] = counts
    rv[communities.codes < 0] = 0
    return rv


def missing_common_neighbor(G, u, v, communities):
    """The id of the one common neighbor of `u` and `v`, not `u` or `v`, without a community."""
    A = G.get_property("offdiag")
    row = binary.first(A[int(u), :].new() & A[int(v), :].new()).new()
    [rv] = binary.first(row & communities.missing).new().to_coo(values=False)[0].tolist()
    return rv
