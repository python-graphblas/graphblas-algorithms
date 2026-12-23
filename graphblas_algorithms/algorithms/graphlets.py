import numpy as np
from graphblas import Matrix, Vector, agg, binary, monoid, select, unary
from graphblas.semiring import plus_first, plus_pair, plus_second, plus_times

from ._chunks import split_by_cost
from ._helpers import as_sparse, as_undirected_graph, axb_options, new_sparse
from .cluster import edge_triangles

__all__ = ["graphlet_counts"]

# Rows, or edges, are taken in chunks whose products may hold up to this many entries.
_PAIRS_PER_CHUNK = 2**22

# `_CONTAINS[i][j]` is how often a node in place `j` of its subgraph is in place `i` of one with the
# same nodes and fewer edges. In a clique, 15, it is at the end of 6 paths, 5.
_CONTAINS = {
    2: {4: 2},
    3: {4: 1},
    5: {9: 2, 10: 1, 12: 2, 13: 4, 14: 2, 15: 6},
    6: {10: 1, 11: 2, 12: 2, 13: 2, 14: 4, 15: 6},
    7: {9: 1, 10: 1, 13: 2, 14: 1, 15: 3},
    8: {11: 1, 14: 1, 15: 1},
    9: {13: 2, 15: 3},
    10: {13: 2, 14: 2, 15: 6},
    11: {14: 2, 15: 3},
    12: {13: 1, 14: 1, 15: 3},
    13: {15: 3},
    14: {15: 3},
}


def graphlet_counts(G):
    """How many small subgraphs of each kind each node is in: 16 numbers that describe its place.

    Two nodes with similar numbers have similar roles, such as the center of a star or a member of
    a dense group, though they may be far from each other.

    Parameters
    ----------
    G : Graph
        Edge weights and self-loops are ignored.

    Returns
    -------
    Matrix
        A row for each node and a column for each place that a node can have in a connected
        subgraph of up to four nodes. Every entry is an integer, and there, even if it is 0.

        | Column | Subgraph | Place of the node |
        | --- | --- | --- |
        | 0 | the node alone | always 1 |
        | 1 | an edge | an end; this is the degree |
        | 2, 3 | a path of 3 nodes | 2: an end, 3: the middle |
        | 4 | a triangle | any |
        | 5, 6 | a path of 4 nodes | 5: an end, 6: between the ends |
        | 7, 8 | a star of 4 nodes | 7: a leaf, 8: the center |
        | 9 | a triangle and an edge from it | the far end of that edge |
        | 10, 11 | the same | 10: only in the triangle, 11: where the edge starts |
        | 12 | a square | any |
        | 13, 14 | a square with one diagonal | 13: not on the diagonal, 14: on it |
        | 15 | a clique of 4 nodes | any |

    Raises
    ------
    OverflowError
        If a number may reach 2**63. The center of a star does with 3.8 million leaves.

    Notes
    -----
    The subgraphs have every edge that `G` has between their nodes: a triangle is not also three
    paths. For one column by name, use `G.vector_to_dict(counts[:, 4].new())`, and for a table of
    all, `pd.DataFrame(counts.to_dense(), index=list(G))`.

    The counts can range widely, so compare their logarithms, and leave out column 0, which is the
    same for all. This finds the ten nodes with the most similar roles to each:

        logs = counts[:, 1:].new().apply(gb.unary.log1p).new()
        ga.node_similarity(logs, "cosine", top_k=10)

    That compares every two nodes. In a large graph, pass the rows of a few as `nodes`.

    A graph of millions of edges takes seconds, but a dense one is slow: a minute or two for a
    complete graph of 2,000 nodes.

    Columns 1 to 15 are the graphlet degrees of a node, in the order of the reference. This gives
    them as the orbits 0 to 14, in the order of ORCA and most of the literature:

        counts[:, [*range(1, 9), 12, 9, 10, 11, 13, 14, 15]].new()

    References
    ----------
    D. Floros, N. Pitsianis and X. Sun, "Fast Graphlet Transform of Sparse Graphs", HPEC 2020.
    """
    G = as_undirected_graph(G)
    A, degrees = G.get_properties("offdiag degrees-")
    d = degrees.to_dense(0).astype(np.uint64)
    # The number of triangles on each edge that is in one
    on_edge = select.valuene(edge_triangles(G), 0).new()
    triangles = _row_sums(on_edge) // 2

    # First how often each subgraph is there, whatever other edges there are between its nodes.
    # No other count is larger than all of these: by `_CONTAINS`, whatever is counted in 4 or in 9
    # to 15 also counts in 3, 5 or 6, at least as often.
    largest = _from_degrees(A, d.astype(float), triangles.astype(float))
    if max(count.max(initial=0) for count in largest.values()) >= 2**63 * (1 - 1e-9):
        raise OverflowError("A node may be in 2**63 or more subgraphs of one kind")
    # Sums below may pass 2**64 and wrap, which leaves the final counts right
    counts = np.empty((16, len(G)), np.uint64)
    for i, count in _from_degrees(A, d, triangles).items():
        counts[i] = count
    counts[0] = 1
    counts[1] = d
    counts[4] = triangles
    counts[9] = _times(A, triangles) - 2 * triangles
    counts[10] = plus_times["UINT64"](on_edge @ Vector.from_dense(d - 2)).new().to_dense(0)
    counts[11] = triangles * (d - 2)
    counts[12] = _squares(A)
    around = plus_second(on_edge @ on_edge.T).new(mask=on_edge.S, **axb_options(on_edge.S, "dot"))
    counts[13] = _row_sums(around) // 2 - triangles
    counts[14] = _row_sums(binary.times(on_edge & (on_edge - 1).new()).new()) // 2
    counts[15] = _cliques(on_edge)
    # Take off those that have further edges
    for i in sorted(_CONTAINS, reverse=True):
        for larger, times in _CONTAINS[i].items():
            counts[i] -= times * counts[larger]
    return Matrix.from_dense(counts.T.astype(np.int64), name="graphlet_counts")


def _times(A, x):
    """The sum of `x` over the neighbors of each node."""
    return plus_second[x.dtype](A @ Vector.from_dense(x)).new().to_dense(0)


def _row_sums(A):
    return A.reduce_rowwise(monoid.plus).new().to_dense(0).astype(np.uint64)


def _pairs(x):
    return x * (x - 1) // 2


def _from_degrees(A, d, triangles):
    """The counts that follow from degrees and triangles, in the type of `d`."""
    pairs = _pairs(d)
    steps = _times(A, d) - d
    if d.dtype == float:
        claws = pairs * (d - 2) / 3
    else:  # without a product that may pass 2**64 before it is divided
        claws = np.where(pairs % 3 == 0, pairs // 3 * (d - 2), pairs * ((d - 2) // 3))
    return {
        2: steps,
        3: pairs,
        5: _times(A, steps) - d * (d - 1) - 2 * triangles,
        6: (d - 1) * steps - 2 * triangles,
        7: _times(A, _pairs(d - 1)),
        8: claws,
    }


def _by_degree(A):
    """`A` with the nodes in the order of their degrees, and that order."""
    order = np.argsort(A.reduce_rowwise(agg.count).new().to_dense(0), kind="stable")
    return unary.one[int](A[order, order].new()).new(), order


def _back(count, order):
    result = np.empty_like(count)
    result[order] = count
    return result


def _squares(A):
    """The number of cycles of four nodes through each node, with or without diagonals.

    Each is found from its last node by degree, `u`, so the work is the sum over the edges of the
    lesser degree. That of `A @ A` is the sum of the squares of the degrees.
    """
    A, order = _by_degree(A)
    A = as_sparse(A)  # only here: `_cliques` is faster with a bitmap
    count = np.zeros(A.nrows, np.uint64)
    L = select.tril(A).new()
    for start, stop in split_by_cost(_times(L, _row_sums(A)), _PAIRS_PER_CHUNK):
        part = L[start:stop, :].new()
        # In row u, for each w before it, how many nodes before u are next to both
        P = select.tril(plus_pair(part @ A).new(), start - 1).new()
        P << select.valuegt(P, 1)
        others = (P - 1).new()
        squares = binary.times(P & others).new()  # twice the number
        count[start:stop] += _row_sums(squares) // 2
        count += _row_sums(squares.T) // 2
        between = plus_first(others @ A.T).new(mask=part.S, **axb_options(part.S, "dot"))
        count += _row_sums(between.T)
    return _back(count, order)


def _cliques(A):
    """The number of cliques of four nodes at each node."""
    A, order = _by_degree(A)
    count = np.zeros(A.nrows, np.uint64)
    U = select.triu(A).new()
    u, v, _ = U.to_coo(values=False)
    u, v = u.astype(np.int64), v.astype(np.int64)
    sizes = _row_sums(U)
    for start, stop in split_by_cost(sizes[u] + sizes[v], _PAIRS_PER_CHUNK):
        ends = u[start:stop], v[start:stop]
        # A row for each edge u -> v, and an entry for each w after v that is next to both
        T = new_sparse(binary.pair[int](U[ends[0], :].new() & U[ends[1], :].new()))
        # For each of those w, how many others in the row are next to it
        cliques = plus_pair(T @ A.T).new(mask=T.S, **axb_options(T.S, "dot"))
        count += _row_sums(cliques.T)
        for ids in ends:
            np.add.at(count, ids, _row_sums(cliques) // 2)
    return _back(count, order)
