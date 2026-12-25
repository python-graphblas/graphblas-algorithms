from functools import wraps
from math import inf

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, binary, unary
from graphblas.semiring import any_first, any_second, plus_first, plus_pair

from ._bfs import walk
from ._helpers import (
    as_graph,
    as_sparse,
    as_undirected_graph,
    axb_options,
    check_argument,
    check_size,
    rows_of_pairs,
    undirected_degrees,
)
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

# The graph is read for its structure only. A score with a degree or a distance in it is defined for
# undirected graphs.


def _of_pairs(score):
    """`score` for labels, and for a Matrix too. `score` itself is the attribute `by_row`.

    That takes a Graph and row numbers: two arrays of one length, or a single number as `u`, to
    score with every one in `v`.
    """

    @wraps(score)
    def by_label(G, u, v, *args, **kwargs):
        G = as_graph(G)
        return score(G, *rows_of_pairs(G, u, v), *args, **kwargs)

    by_label.by_row = score
    return by_label


def _row_sizes(G):
    """Each node's number of neighbors, itself included when it has a self-loop."""
    return G._cacheit("row_sizes", lambda: G.get_property("degrees+").to_dense(fill_value=0))


def _degrees(G):
    """Each node's degree, a self-loop counted twice."""
    return G._cacheit("nx_degrees", lambda: undirected_degrees(G).to_dense(fill_value=0))


def _inverse(G, name, func):
    """`1 / func(degree)` for each node with neighbors, as a Vector."""

    def compute():
        degrees = _degrees(G)
        ids = np.flatnonzero(degrees)
        with np.errstate(divide="ignore"):  # log(1) is 0
            return Vector.from_coo(ids, 1 / func(degrees[ids]), float, size=len(G))

    return G._cacheit(name, compute)


def _at_pairs(X, u, v, missing):
    """The entry of `X` in each row `u[k]` and column `v[k]`, or `missing` where it has none.

    `X` is a Matrix, or a product of two, of which nothing else is computed.
    """
    size = np.uint64(X.ncols)
    pairs = u.astype(np.uint64) * size + v.astype(np.uint64)
    distinct, inverse = np.unique(pairs, return_inverse=True)
    rows, cols = np.divmod(distinct, size)
    P = Matrix.from_coo(rows, cols, True, nrows=X.nrows, ncols=X.ncols, name="pairs")
    C = Matrix(X.dtype, X.nrows, X.ncols)
    C(P.S, **axb_options(P.S)) << X
    rows, cols, values = C.to_coo()
    rv = np.full(len(distinct), missing)
    rv[np.searchsorted(distinct, rows * size + cols)] = values
    return rv[inverse]


# `_factors` makes a bitmap, a byte for each two nodes, if the pairs have at least this many
# neighbors to read for each byte of it, and it has at most this many bytes for each entry of `A`,
# and in all.
_NEIGHBORS_PER_BYTE = 0.5
_BYTES_PER_ENTRY = 32
_MOST_BYTES = 2**28


def _factors(G, A, u, v):
    """`X, Y` for counting the common neighbors of the pairs, the entries of `X @ Y.T`.

    Both are `A`, so that two rows are merged, or `Y` is a bitmap if that is faster. Then each
    neighbor of one node is looked up in the row of the other, which is several times as fast for
    many pairs in a dense graph.
    """
    n_bytes = A.nrows * A.ncols
    if n_bytes > min(_BYTES_PER_ENTRY * A.nvals, _MOST_BYTES) or gb.backend != "suitesparse":
        return A, A
    sizes = _row_sizes(G)
    if sizes[u].sum() + sizes[v].sum() < _NEIGHBORS_PER_BYTE * n_bytes:
        return A, A
    # Assigning to a Matrix that is set to be a bitmap would take twice the memory for a moment
    B = unary.one[bool](A).new()
    B.ss.config["sparsity_control"] = "bitmap"
    return as_sparse(A), B  # two bitmaps would be as slow as none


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
    if weights is None:
        X, Y = _factors(G, A, u, v)
        return _at_pairs(plus_pair[int](X @ Y.T), u, v, 0)
    L = any_second(A @ weights.diag()).new()  # each neighbor's weight in its column
    return _at_pairs(plus_first[float](L @ A.T), u, v, 0.0)


def _pair_distances(G, u, v):
    """The number of edges on a shortest path joining each pair, inf where none does."""
    if np.ndim(u) == 0:
        return walk(G, [int(u)])[0].to_dense(inf, dtype=float)[v]
    rv = np.full(len(u), inf)
    # A breadth-first search from each distinct node at the end with fewer of them.
    if len(np.unique(v)) < len(np.unique(u)):
        u, v = v, u
    sources, source_index = np.unique(u, return_inverse=True)
    start = 0
    for _ids, D in distance_batches(G, sources):
        stop = start + D.nrows
        selected = np.flatnonzero((source_index >= start) & (source_index < stop))
        rows = source_index[selected] - start
        rv[selected] = _at_pairs(D, rows, v[selected], inf)
        start = stop
    return rv


@_of_pairs
def jaccard_coefficient(G, u, v):
    """Shared neighbors over all neighbors of the two nodes; 0 where neither has any.

    In a directed graph the neighbors are the successors.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
    u, v : label, or list or array of labels
        The two nodes of each pair. One label is scored with each node of a list, or of a Vector in
        row order. For nodes known by row number, such as those of a Matrix, pass
        `G.list_to_keys(rows)`.

    Returns
    -------
    number or array
        The score of each pair.

    Examples
    --------
    Who has the same friends as Ann? Bob does, so the two may know each other:

    >>> import graphblas_algorithms as ga
    >>> one, other = ["ann", "ann", "bob", "bob", "cat"], ["cat", "dan", "cat", "dan", "eve"]
    >>> friends = ga.Graph.from_edges(one, other)
    >>> others = ["bob", "eve"]
    >>> dict(zip(others, ga.jaccard_coefficient(friends, "ann", others).tolist()))
    {'bob': 1.0, 'eve': 0.5}
    """
    shared = _pair_sums(G, u, v)
    if G.get_property("has_self_edges"):
        # A self-loop makes a node its own neighbor, which the union counts.
        overlap = _pair_sums(G, u, v, A=G.get_property("A"))
    else:
        overlap = shared
    sizes = _row_sizes(G)
    return shared / np.maximum(sizes[u] + sizes[v] - overlap, 1)


@_of_pairs
def resource_allocation_index(G, u, v):
    """The sum of 1 / degree over the common neighbors.

    `u` and `v` are as for `jaccard_coefficient`.
    """
    G = as_undirected_graph(G)
    return _pair_sums(G, u, v, _inverse(G, "inverse_degrees", np.asarray))


@_of_pairs
def adamic_adar_index(G, u, v):
    """The sum of 1 / log(degree) over the common neighbors; inf where one has degree 1.

    `u` and `v` are as for `jaccard_coefficient`.
    """
    G = as_undirected_graph(G)
    return _pair_sums(G, u, v, _inverse(G, "inverse_log_degrees", np.log))


@_of_pairs
def preferential_attachment(G, u, v):
    """The product of the two degrees.

    `u` and `v` are as for `jaccard_coefficient`.
    """
    G = as_undirected_graph(G)
    degrees = _degrees(G)
    return degrees[u] * degrees[v]


@_of_pairs
def common_neighbor_centrality(G, u, v, alpha=0.8):
    """`alpha` times the number of common neighbors plus `1 - alpha` times n over the distance.

    The number of common neighbors alone, as integers, when `alpha` is 1. The distance is a number
    of edges, and a pair without a path gets nothing for it. A pair of one node has no meaningful
    score. `u` and `v` are as for `jaccard_coefficient`.

    Unless `alpha` is 1, it searches from each distinct node of `u`, or of `v` if those are fewer.
    """
    G = as_undirected_graph(G, weighted=False)
    shared = _pair_sums(G, u, v)
    if alpha == 1:
        return shared
    distances = _pair_distances(G, u, v)
    with np.errstate(divide="ignore", invalid="ignore"):
        return alpha * shared + (1.0 - alpha) * len(G) / distances


def edges_within(G, groups):
    """The edges between two nodes of one group, as a Matrix of True. Self-loops are left out.

    `groups` is a Vector with a number for each node, which says what group it is in.
    """
    G = as_graph(G)
    A = G.get_property("offdiag")
    check_argument(G, groups, "groups")
    D = groups.diag()
    # In their own type: with that of the weights, it can be floats, which round large integers
    dtype = groups.dtype
    same = binary.eq(any_first[dtype](D @ A) & any_second[dtype](A @ D)).new()
    return same.select("==", True).new(name="edges_within")


def _check_within(G, within):
    """Raises unless `within`, `edges_within` of the communities of the nodes, is one for `G`."""
    check_argument(G, within, "within", Matrix)
    check_size(G, within, "within", "nrows")


@_of_pairs
def cn_soundarajan_hopcroft(G, u, v, within):
    """The number of common neighbors, where one in the same community as both counts twice.

    In a directed graph the neighbors are the successors. `u` and `v` are as for
    `jaccard_coefficient`, and `within` is `edges_within` of the communities.
    """
    _check_within(G, within)
    return _pair_sums(G, u, v) + _pair_sums(G, u, v, A=within)


@_of_pairs
def ra_index_soundarajan_hopcroft(G, u, v, within):
    """The sum of 1 / degree over the common neighbors in the same community as both.

    `u` and `v` are as for `jaccard_coefficient`, and `within` is `edges_within` of the communities.
    """
    G = as_undirected_graph(G)
    _check_within(G, within)
    return _pair_sums(G, u, v, _inverse(G, "inverse_degrees", np.asarray), A=within)


@_of_pairs
def within_inter_cluster(G, u, v, within, delta=0.001):
    """The common neighbors in the same community as both, over the others plus `delta`.

    In a directed graph the neighbors are the successors. `u` and `v` are as for
    `jaccard_coefficient`, and `within` is `edges_within` of the communities. `delta` is above 0.
    """
    if not delta > 0:
        raise ValueError(f"delta must be above 0; got {delta}")
    _check_within(G, within)
    inside = _pair_sums(G, u, v, A=within)
    return inside / (_pair_sums(G, u, v) - inside + delta)
