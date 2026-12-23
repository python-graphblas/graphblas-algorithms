import numpy as np
from graphblas import Matrix, Vector, binary, replace, select, unary
from graphblas.semiring import any_pair, plus_first, plus_pair, plus_second, plus_times

from ._helpers import as_graph, as_undirected_graph, axb_options, offdiag_as_stored

__all__ = [
    "average_clustering",
    "clustering",
    "edge_triangles",
    "generalized_degree",
    "single_clustering",
    "single_generalized_degree",
    "single_square_clustering",
    "single_triangle",
    "square_clustering",
    "total_triangles",
    "transitivity",
    "triangles",
]


def _scaled(G, *matrices):
    """Each of `matrices` divided by the heaviest edge, self-loops included, and cube-rooted.

    NetworkX divides by that maximum. A graph with no edges has none, and nothing is scaled.
    """
    maxval = G.get_property("max_element+")
    if maxval.is_empty:
        return matrices
    return tuple(unary.cbrt(matrix / maxval) for matrix in matrices)


def single_triangle(G, node, *, weighted=False):
    """`triangles` of the node labeled `node`, as a number."""
    G = as_undirected_graph(G)
    index = G._key_to_id[node]
    r = G._A[index, :].new()
    # Pretty much all the time is spent here taking TRIL, which is used to ignore self-edges
    L = G.get_property("L-")
    if G.get_property("has_self_edges"):
        del r[index]  # Ignore self-edges
    if weighted:
        L, r = _scaled(G, L, r)
        semiring = plus_times
    else:
        semiring = plus_pair
    val = semiring(L @ r).new(mask=r.S, **axb_options(r.S, "dot"))
    if weighted:
        val *= r
    return val.reduce().get(0)


def triangles(G, *, weighted=False, mask=None):
    """The number of triangles through each node of an undirected graph.

    An integer Vector in which a missing entry is 0. With `weighted` it is a float Vector, and a
    triangle counts as the cube root of the product of its weights, each divided by the greatest in
    the graph. With one negative weight it counts as negative. `mask`, such as `v.S`, says which
    nodes to look at; by default all. Self-loops are ignored.

    Examples
    --------
    Dan is in no triangle, so the Vector has no entry for Dan; `fill_value` puts a 0 there:

    >>> import graphblas_algorithms as ga
    >>> friends = ga.Graph.from_edges(["ann", "ann", "bob", "cat"], ["bob", "cat", "cat", "dan"])
    >>> friends.vector_to_dict(ga.triangles(friends), fill_value=0)
    {'ann': 1, 'bob': 1, 'cat': 1, 'dan': 0}
    """
    G = as_undirected_graph(G)
    L, U = G.get_properties("L- U-")
    if weighted:
        L, U = _scaled(G, L, U)
    return _triangles(L, U, weighted=weighted, mask=mask)


def _triangles(L, U, *, weighted, mask=None):
    """Triangles at each node of the undirected graph with lower and upper triangles L and U.

    With `weighted`, a triangle counts as the product of its three edges.
    """
    # Can we apply the mask earlier in the computation?
    semiring = plus_times if weighted else plus_pair
    C = semiring(L @ L.T).new(mask=L.S, **axb_options(L.S, "dot"))
    D = semiring(U @ L.T).new(mask=U.S, **axb_options(U.S, "dot"))
    if weighted:
        C *= L
        D *= U
    # A mask on each reduction would save little, and SuiteSparse can loop forever (`axb_options`)
    return (C.reduce_rowwise().new() + C.reduce_columnwise().new() + D.reduce_rowwise().new()).new(
        mask=mask, name="triangles"
    )


def edge_triangles(G):
    """The number of triangles each edge is in, which is how many neighbors its ends share.

    Parameters
    ----------
    G : Graph
        Edge weights and self-loops are ignored.

    Returns
    -------
    Matrix
        An integer for every edge, in both directions, and 0 for an edge in no triangle. A
        self-loop has no value.
    """
    G = as_undirected_graph(G)
    A, L = offdiag_as_stored(G), G.get_property("L-")
    counts = Matrix(int, len(G), len(G))
    counts(L.S) << 0
    counts(L.S, binary.plus, **axb_options(L.S, "dot")) << plus_pair(A @ A.T)
    return binary.any(counts | counts.T).new(name="edge_triangles")


def total_triangles(G):
    """The number of triangles in an undirected graph. Self-loops are ignored."""
    G = as_undirected_graph(G)
    # We use SandiaDot method, because it's usually the fastest on large graphs.
    # For smaller graphs, Sandia method is usually faster: plus_pair(L @ L).new(mask=L.S)
    L, U = G.get_properties("L- U-")
    closed = plus_pair(L @ U.T).new(mask=L.S, **axb_options(L.S, "dot"))
    return closed.reduce_scalar().get(0)


def transitivity(G):
    """How many of the pairs of edges that share a node are closed by a third edge, as a share.

    In a directed graph a pair is an edge `u -> v` and then another, `u -> w`, and the edge `v -> w`
    closes it. Self-loops are ignored. It is 0 if nothing is closed.
    """
    G = as_graph(G)
    if G.is_directed():
        A = G.get_property("offdiag")
        closed = plus_pair(A @ A.T).new(mask=A.S, **axb_options(A.S, "dot"))
        closed = closed.reduce_scalar().get(0)
    else:
        closed = 6 * total_triangles(G)
    if closed == 0:
        return 0
    degrees = G.get_property("row_degrees-")
    return closed / (degrees * (degrees - 1)).reduce().value


def clustering(G, *, weighted=False, mask=None):
    """How many of the triangles that could go through each node do, as a share.

    A float Vector in which a missing entry is 0. In a directed graph an edge can go either way or
    both, and each choice of directions makes a triangle. With `weighted`, a triangle counts as the
    cube root of the product of its weights, each divided by the greatest in the graph, so a NaN
    weight gives NaN to the nodes whose triangles have it. A triangle with one negative weight
    counts as negative. `mask`, such as `v.S`, says which nodes to look at; by default all.
    Self-loops are ignored.

    Examples
    --------
    Ann's two friends know each other. Of the three pairs of Cat's friends, one does:

    >>> import graphblas_algorithms as ga
    >>> friends = ga.Graph.from_edges(["ann", "ann", "bob", "cat"], ["bob", "cat", "cat", "dan"])
    >>> friends.vector_to_dict(ga.clustering(friends), fill_value=0.0)
    {'ann': 1.0, 'bob': 1.0, 'cat': 0.3333333333333333, 'dan': 0.0}
    """
    G = as_graph(G)
    if not G.is_directed():
        tri = 2 * triangles(G, weighted=weighted, mask=mask)
        degrees = G.get_property("degrees-")
        return (tri / (degrees * (degrees - 1))).new(name="clustering")
    A = G.get_property("offdiag")
    if weighted:
        [A] = _scaled(G, A)
    else:
        A = unary.one[int](A)
    # A triangle counts once for each way to pick a direction along each of its sides, so an edge
    # of the undirected graph `A + A.T` counts as 2 when it goes both ways.
    S = binary.plus(A | A.T).new(name="S")
    L = select.tril(S).new(name="L")
    U = select.triu(S).new(name="U")
    tri = _triangles(L, U, weighted=True, mask=mask)
    recip_degrees, total_degrees = G.get_properties("recip_degrees- total_degrees-", mask=mask)
    denom = total_degrees * (total_degrees - 1) - 2 * recip_degrees
    return (tri / denom).new(name="clustering")


def single_clustering(G, node, *, weighted=False):
    """`clustering` of the node labeled `node`, as a number."""
    G = as_graph(G)
    if not G.is_directed():
        tri = 2 * single_triangle(G, node, weighted=weighted)
        if tri == 0:
            return 0
        index = G._key_to_id[node]
        degree = G._A[index, :].nvals
        if G._A.get(index, index) is not None:
            degree -= 1
        return tri / (degree * (degree - 1))
    A = G.get_property("offdiag")
    index = G._key_to_id[node]
    if weighted:
        [A] = _scaled(G, A)
        semiring = plus_times
    else:
        semiring = plus_pair
    r = A[index, :]
    c = A[:, index]
    tris = []
    for x, y in [(c, c), (c, r), (r, c), (r, r)]:
        v = semiring(A @ x).new(mask=y.S, **axb_options(y.S, "dot"))
        if weighted:
            v *= y
        tris.append(v.reduce().new())
    # Getting Python scalars are blocking operations, so we do them last
    tri = sum(t.get(0) for t in tris)
    if tri == 0:
        return 0
    total_degrees = c.nvals + r.nvals
    recip_degrees = binary.pair(c & r).nvals
    return tri / (total_degrees * (total_degrees - 1) - 2 * recip_degrees)


def average_clustering(G, *, count_zeros=True, weighted=False, mask=None):
    """The mean of `clustering` over the nodes, or over those where it is not 0.

    `count_zeros=False` leaves out the nodes where it is 0. `weighted` and `mask` are as for
    `clustering`. Raises ZeroDivisionError if no node is left to take the mean of.
    """
    c = clustering(G, weighted=weighted, mask=mask)
    val = c.reduce().get(0)
    if not count_zeros:
        # A triangle with an edge of weight 0 leaves an explicit 0
        return val / select.valuene(c, 0).new().nvals
    if mask is not None:
        seen = Vector(bool, c.size)
        seen(mask) << True
        return val / seen.nvals
    return val / c.size


def _offdiag_transpose(G):
    """The transpose of the property "offdiag"."""
    if not G.is_directed():
        return G.get_property("offdiag")
    AT, has_self_edges = G.get_properties("AT has_self_edges")
    return select.offdiag(AT).new(name="offdiag_T") if has_self_edges else AT


def single_square_clustering(G, node):
    """`square_clustering` of the node labeled `node`, as a number."""
    G = as_graph(G)
    idx = G._key_to_id[node]
    A, degrees = G.get_properties("offdiag degrees-")  # a square has four distinct nodes
    deg = degrees.get(idx, 0)
    if deg <= 1:
        return 0
    # P2 from https://arxiv.org/pdf/2007.11111.pdf; we'll also use it as scratch
    v = A[idx, :].new(name="v")
    p2 = plus_pair(v @ _offdiag_transpose(G)).new(name="p2")
    del p2[idx]
    # Denominator is thought of as the total number of squares that could exist.
    # We use the definition from https://arxiv.org/pdf/0710.0117v1.pdf (equation 2).
    #
    # (1) Subtract 1 for each edge where u-w or w-u are connected (which would make triangles)
    denom = -plus_first(p2 @ v).get(0)
    if G.is_directed():
        near = any_pair[bool](v @ A).new(name="near")
        near(v.S) << True
        p2 = p2.dup(mask=near.S)
    # Numerator: number of squares
    # Based on https://arxiv.org/pdf/2007.11111.pdf (sigma_12, c_4)
    p2(binary.times) << p2 - 1
    squares = p2.reduce().get(0) // 2
    if squares == 0:
        return 0
    # (2) Subtract 1 for each u and 1 for each w for all combos: degrees * (degrees - 1)
    denom -= deg * (deg - 1)
    # (3) The main contribution to the denominator: degrees[u] + degrees[w] for each u-w combo.
    # This is the only positive term.
    denom += plus_second[degrees.dtype](v @ degrees).value * (deg - 1)  # edges, not their values
    # (4) Subtract the number of squares
    denom -= squares
    # And we're done!
    return squares / denom if denom > 0 else 0


def square_clustering(G, nodes=None):
    """The share of the possible squares at each node that exist; no entry where that is 0.

    `nodes`, a list of labels or a Vector, says which nodes to look at, by default all. In a
    directed graph the neighbors of a node are its successors, and the corner opposite a node has to
    be one or two steps from it.
    """
    G = as_graph(G)
    return square_clustering_of(G, G.list_to_ids(nodes))


def square_clustering_of(G, ids):
    """`square_clustering` of the nodes in the rows `ids`, or of all if None."""
    # It may use a lot of memory, because we compute `P2 = A @ A.T`
    #
    # Pseudocode:
    #   P2(~degrees.diag().S) = plus_pair(A @ A.T)
    #   tri = first(P2 & A).reduce_rowwise()
    #   squares = (P2 * (P2 - 1)).reduce_rowwise() / 2
    #   uw_count = degrees * (degrees - 1)
    #   uw_degrees = plus_times(A @ degrees) * (degrees - 1)
    #   square_clustering = squares / (uw_degrees - uw_count - tri - squares)
    #
    A, degrees = G.get_properties("offdiag degrees-")  # a square has four distinct nodes
    # P2 from https://arxiv.org/pdf/2007.11111.pdf; we'll also use it as scratch
    if ids is not None:
        v = Vector.from_coo(ids, True, size=degrees.size)
        Asubset = binary.second(v & A).new(name="A_subset")
        AT = _offdiag_transpose(G)
    else:
        Asubset = A
        AT = _offdiag_transpose(G) if G.is_directed() else A.T
    D = degrees.diag(name="D")
    P2 = plus_pair(Asubset @ AT).new(mask=~D.S, name="P2")

    # Denominator is thought of as the total number of squares that could exist.
    # We use the definition from https://arxiv.org/pdf/0710.0117v1.pdf (equation 2).
    #   denom = uw_degrees - uw_count - tri - squares
    #
    # (1) Subtract 1 for each edge where u-w or w-u are connected (i.e., triangles)
    #   tri = first(P2 & A).reduce_rowwise()
    D << binary.first(P2 & Asubset)
    neg_denom = D.reduce_rowwise().new(name="neg_denom")
    del D
    if G.is_directed():
        # Two nodes may share successors with neither within two steps of the other
        P2 << select.valuegt(P2, 1)
        near = any_pair[bool](Asubset @ A).new(mask=P2.S, name="near", **axb_options(P2.S))
        near(binary.lor) << binary.pair[bool](P2 & Asubset)
        P2 << P2.dup(mask=near.S)
        del near

    # Numerator: number of squares
    # Based on https://arxiv.org/pdf/2007.11111.pdf (sigma_12, c_4)
    #   squares = (P2 * (P2 - 1)).reduce_rowwise() / 2
    # P2 is by far the largest thing here, so make one more matrix of its size, not two
    squares = binary.times(P2 & P2).new().reduce_rowwise().new(name="squares")
    squares(binary.minus) << P2.reduce_rowwise()
    del P2
    squares(squares.V, replace) << binary.cdiv(squares, 2)  # Drop zeros

    # (2) Subtract 1 for each u and 1 for each w for all combos: degrees * (degrees - 1)
    #   uw_count = degrees * (degrees - 1)
    denom = (degrees - 1).new(mask=squares.S, name="denom")
    neg_denom(binary.plus) << degrees * denom

    # (3) The main contribution to the denominator: degrees[u] + degrees[w] for each u-w combo.
    #   uw_degrees = plus_times(A @ degrees) * (degrees - 1)
    # denom(binary.times) << plus_times(A @ degrees)
    options = axb_options(denom.S, "dot")
    # Edges, not their values
    denom(binary.times, denom.S, **options) << plus_second(Asubset @ degrees)

    # (4) Subtract the number of squares
    denom(binary.minus) << binary.plus(neg_denom & squares)

    # In a directed graph this can be 0 or less at a node that has squares
    denom << select.valuegt(denom, 0)

    # And we're done!  This result does not include 0s
    return (squares / denom).new(name="square_clustering")


def generalized_degree(G, *, mask=None):
    """How many edges of each node are in no triangle, in one, in two and so on.

    An integer Matrix with a row for each node of an undirected graph: the entry in column `k` is
    the number of its edges that are in exactly `k` triangles, and a missing one is 0. `mask`, such
    as `v.S`, says which nodes to look at; by default all. Self-loops are ignored.
    """
    G = as_undirected_graph(G)
    # Not benchmarked or optimized
    A = offdiag_as_stored(G)
    Tri = Matrix(int, A.nrows, A.ncols, name="Tri")
    if mask is not None:
        v_mask = mask.new()  # not `mask.parent`, which a complemented mask does not stand for
        Tri << binary.pair(v_mask & A)  # Mask out rows
        Tri(Tri.S) << 0
    else:
        Tri(A.S) << 0
    Tri(Tri.S, binary.second, **axb_options(Tri.S, "dot")) << plus_pair(Tri @ A.T)
    rows, cols, vals = Tri.to_coo()
    # The column index indicates the number of triangles an edge participates in.
    # The largest this can be is `A.ncols - 1`.  Values is count of edges.
    return Matrix.from_coo(
        rows,
        vals,
        np.ones(vals.size, dtype=int),
        dup_op=binary.plus,
        nrows=A.nrows,
        ncols=max(A.ncols - 1, 0),
        name="generalized_degree",
    )


def single_generalized_degree(G, node):
    """`generalized_degree` of the node labeled `node`: its row, as a Vector."""
    G = as_graph(G)
    # Not benchmarked or optimized
    index = G._key_to_id[node]
    v = Vector(bool, len(G))
    v[index] = True
    return generalized_degree(G, mask=v.S)[index, :].new(name=f"generalized_degree_{index}")
