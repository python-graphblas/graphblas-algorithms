import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, binary, monoid, replace, select, unary
from graphblas.core.mask import StructuralMask
from graphblas.semiring import any_pair, plus_first, plus_pair, plus_second, plus_times

from graphblas_algorithms.classes._labels import vector_from_ids

from ._helpers import (
    as_graph,
    as_sparse,
    as_undirected_graph,
    axb_options,
    offdiag_as_stored,
)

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


# With fewer entries, all rows of a matrix take a millisecond or two, and to choose saves little
_SMALL = 20_000

# `_shared` makes a bitmap for at least so many edges, for with fewer it saves less than it takes to
# set up, and of at most so many bytes
_FEWEST_EDGES = 5_000
_MOST_BYTES = 2**31


def _scaled(G, *matrices):
    """Each of `matrices` divided by the heaviest edge, self-loops included, and cube-rooted.

    NetworkX divides by that maximum. A graph with no edges has none, and any number will do.
    """
    maxval = G.get_property("max_element+")
    if maxval.is_empty:
        maxval = 1.0
    return tuple(unary.cbrt(matrix / maxval).new() for matrix in matrices)


def _sides(G, weighted, *matrices):
    """What an edge counts in a triangle of a directed graph, `_scaled` or 1."""
    if weighted:
        return _scaled(G, *matrices)
    return tuple(unary.one[int](matrix).new() for matrix in matrices)


def _rows(nodes, A, *, weighted=True):
    """The rows of `A` for which the Vector `nodes` has an entry, as a Matrix of the same shape.

    If not `weighted`, the values are 1, and those of `A` can be of any type.
    """
    return (binary.second[A.dtype] if weighted else binary.pair)(nodes & A).new()


def _rows_to_scale(nodes, A):
    """What to scale of `A` for a product that needs only these rows of it."""
    return A if A.nvals < _SMALL or 2 * nodes.nvals > A.nrows else _rows(nodes, A)


def _few(G, mask):
    """The nodes that `mask` lets through, if they have less than a twentieth of the edges.

    A Vector of their degrees, without nodes that have no edges; or None if they have more, or if
    there is no mask. To look at their rows takes up to a few times their share of the work for all
    nodes, and time to set up, so a greater share could take longer than all.
    """
    if mask is None or G._A.nvals < _SMALL:
        return None
    directed = G.is_directed()
    most = G._A.nvals * (2 if directed else 1) / 20
    # So many nodes have more edges than that, unless some have none: no need to add up the degrees
    if isinstance(mask, StructuralMask) and mask.parent.nvals > most:
        return None
    nodes = G.get_property("total_degrees-" if directed else "degrees-", mask=mask)
    return nodes if nodes.reduce().get(0) < most else None


def _triangles_in_rows(B, L, *, weighted):
    """`_triangles` of the nodes that have rows in `B`, which are whole rows of the graph.

    Of the lower triangle `L`, the rows of their neighbors will do.
    """
    semiring = plus_times if weighted else plus_pair
    T = semiring(B @ L.T).new(mask=B.S, **axb_options(B.S, "dot"))
    if weighted:
        T *= B
    return T.reduce_rowwise().new(name="triangles")


def single_triangle(G, node, *, weighted=False):
    """`triangles` of the node labeled `node`, as a number."""
    G = as_undirected_graph(G)
    index = G._key_to_id[node]
    r = G._A[index, :].new()
    L = G.get_property("L-")  # nearly all the time of a first call; the graph keeps it
    if G.get_property("has_self_edges"):
        del r[index]  # Ignore self-edges
    if weighted:
        L, r = _scaled(G, _rows_to_scale(r, L), r)
    semiring = plus_times if weighted else plus_pair
    val = semiring(L @ r).new(mask=r.S, **axb_options(r.S, "dot"))
    return (plus_times(val @ r) if weighted else val.reduce()).get(0)


def triangles(G, *, weighted=False, mask=None):
    """The number of triangles through each node of an undirected graph.

    An integer Vector in which a missing entry is 0. With `weighted` it is a float Vector, and a
    triangle counts as the cube root of the product of its weights, each divided by the greatest in
    the graph. With one negative weight it counts as negative. `mask`, such as `v.S`, says which
    nodes to look at; by default all. For a few nodes only their neighbors' edges are read, which
    can take far less time. Self-loops are ignored.

    Examples
    --------
    Dan is in no triangle, so the Vector has no entry for Dan; `fill_value` puts a 0 there:

    >>> import graphblas_algorithms as ga
    >>> friends = ga.Graph.from_edges(["ann", "ann", "bob", "cat"], ["bob", "cat", "cat", "dan"])
    >>> friends.vector_to_dict(ga.triangles(friends), fill_value=0)
    {'ann': 1, 'bob': 1, 'cat': 1, 'dan': 0}
    """
    G = as_undirected_graph(G)
    return _undirected_triangles(G, _few(G, mask), weighted=weighted, mask=mask)


def _undirected_triangles(G, nodes, *, weighted, mask):
    """`triangles`, where `nodes` is what `_few` returns."""
    if nodes is not None:
        B, L = _rows(nodes, G.get_property("offdiag"), weighted=weighted), G.get_property("L-")
        if weighted:
            L = _rows_to_scale(B.reduce_columnwise(monoid.any).new(), L)
            B, L = _scaled(G, B, L)
        return _triangles_in_rows(B, L, weighted=weighted)
    if (ordered := G.get_property("by_degree")) is not None:
        L, order = ordered
        if weighted:
            [L] = _scaled(G, L)
        return _triangles_by_degree(L, order, len(G), weighted=weighted, mask=mask)
    L, U = G.get_properties("L- U-")
    if weighted:
        L, U = _scaled(G, L, U)
    return _triangles(L, U, weighted=weighted, mask=mask)


def _shared(B, L, *, weighted=False):
    """The dot product of row `i` of `B` and row `j` of `L` for each entry `(i, j)` of `B`.

    That is how many neighbors they share, or if `weighted` the sum over them of the products of the
    two values.
    """
    semiring = plus_times if weighted else plus_pair
    # In a dense graph, to look up the entries of `L` in a bitmap is many times as fast as to merge
    # rows. It has a byte for each two nodes, and 8 for a weight: here at most 64 for an edge.
    n_bytes = B.nrows * B.ncols * (9 if weighted else 1)
    if (
        gb.backend != "suitesparse"
        or B.nvals < _FEWEST_EDGES
        or n_bytes > min(64 * B.nvals, _MOST_BYTES)
    ):
        return semiring(B @ L.T).new(mask=B.S, **axb_options(B.S, "dot"))
    B, L = as_sparse(B), as_sparse(L)
    if weighted:
        full = B.dup()
    else:
        full = Matrix(bool, B.nrows, B.ncols)
        full(B.S) << True  # whatever the type of the values
    full.ss.config["sparsity_control"] = "bitmap"  # before `<<` it would have no effect
    return semiring(full @ L.T).new(mask=B.S, axb_method="dot")


def _triangles(L, U, *, weighted, mask=None):
    """Triangles at each node of the undirected graph with lower and upper triangles L and U.

    With `weighted`, a triangle counts as the product of its three edges.
    """
    C, D = _shared(L, L, weighted=weighted), _shared(U, L, weighted=weighted)
    if weighted:
        C *= L
        D *= U
    # A mask on each reduction would save little, and with one SuiteSparse:GraphBLAS can loop
    # forever (`axb_options`)
    return (C.reduce_rowwise().new() + C.reduce_columnwise().new() + D.reduce_rowwise().new()).new(
        mask=mask, name="triangles"
    )


def _triangles_by_degree(L, order, size, *, weighted, mask=None):
    """`_triangles` from the property "by_degree" of a graph of `size` nodes."""
    semiring = plus_times if weighted else plus_pair
    C = _shared(L, L, weighted=weighted)
    D = semiring(L @ L).new(mask=L.S, **axb_options(L.S))
    if weighted:
        C *= L
        D *= L
    # An entry of `C` is for the last two nodes of triangles, and one of `D` for the last and first
    tri = C.reduce_rowwise().new() + C.reduce_columnwise().new() + D.reduce_columnwise().new()
    rv = Vector(C.dtype, size, name="triangles")
    rv[order] = tri
    return rv if mask is None else rv.dup(mask=mask, name="triangles")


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
    ordered = G.get_property("by_degree")
    L = G.get_property("L-") if ordered is None else ordered[0]
    return _shared(L, L).reduce_scalar().get(0)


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
    counts as negative. `mask`, such as `v.S`, says which nodes to look at; by default all. For a
    few nodes only their neighbors' edges are read, which can take far less time. Self-loops are
    ignored.

    Examples
    --------
    Ann's two friends know each other. Of the three pairs of Cat's friends, one does:

    >>> import graphblas_algorithms as ga
    >>> friends = ga.Graph.from_edges(["ann", "ann", "bob", "cat"], ["bob", "cat", "cat", "dan"])
    >>> friends.vector_to_dict(ga.clustering(friends), fill_value=0.0)
    {'ann': 1.0, 'bob': 1.0, 'cat': 0.3333333333333333, 'dan': 0.0}
    """
    G = as_graph(G)
    nodes = _few(G, mask)
    if not G.is_directed():
        tri = 2 * _undirected_triangles(G, nodes, weighted=weighted, mask=mask)
        degrees = G.get_property("degrees-") if nodes is None else nodes
        return (tri / (degrees * (degrees - 1))).new(name="clustering")
    A = G.get_property("offdiag")
    # A triangle counts once for each way to pick a direction along each of its sides, so an edge
    # of the undirected graph `A + A.T` counts as 2 when it goes both ways.
    if nodes is None:
        [A] = _sides(G, weighted, A)
        S = binary.plus(A | A.T).new(name="S")
        # Not `by_degree`: `S` is new in each call, and to sort it takes half as long as the rest
        L = select.tril(S).new(name="L")
        U = select.triu(S).new(name="U")
        tri = _triangles(L, U, weighted=True, mask=mask)
    else:
        B = select.offdiag(_rows_both_ways(G, nodes, weighted)).new()
        neighbors = B.reduce_columnwise(monoid.any).new()
        L = select.tril(_rows_both_ways(G, neighbors, weighted), -1).new(name="L")
        tri = _triangles_in_rows(B, L, weighted=True)
    recip_degrees, total_degrees = G.get_properties("recip_degrees- total_degrees-", mask=mask)
    denom = total_degrees * (total_degrees - 1) - 2 * recip_degrees
    return (tri / denom).new(name="clustering")


def _rows_both_ways(G, nodes, weighted):
    """The rows of `A + A.T`, as `clustering` has it, and any self-loops."""
    out, into = (_rows(nodes, A, weighted=weighted) for A in G.get_properties("offdiag AT"))
    if weighted:
        out, into = _scaled(G, out, into)
    return binary.plus(out | into).new()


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
    all_scaled = weighted and A.nvals < _SMALL
    if all_scaled:
        [A] = _scaled(G, A)
    AT = A.T if all_scaled else G.get_property("AT")
    r, c = A[index, :].new(), AT[index, :].new()
    if G.get_property("has_self_edges"):
        del c[index]
    total_degree = r.nvals + c.nvals
    # As in `clustering`, a neighbor counts as 2 if edges go both ways
    if not all_scaled:
        r, c = _sides(G, weighted, r, c)
    s = binary.plus(r | c).new()
    if weighted and not all_scaled:
        [A] = _scaled(G, _rows_to_scale(s, A))
    semiring = plus_times if weighted else plus_second[int]
    v = semiring(A @ s).new(mask=s.S, **axb_options(s.S, "dot"))
    tri = plus_times(v @ s).get(0)
    if tri == 0:
        return 0
    recip_degree = total_degree - s.nvals
    return tri / (total_degree * (total_degree - 1) - 2 * recip_degree)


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


def offdiag_transpose(G):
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
    # The steps are those of `square_clustering_of`
    v = A[idx, :].new(name="v")
    p2 = plus_pair(v @ offdiag_transpose(G)).new(name="p2")
    del p2[idx]
    tri = plus_first(p2 @ v).get(0)
    if G.is_directed():
        near = any_pair[bool](v @ A).new(name="near")
        near(v.S) << True
        p2 = p2.dup(mask=near.S)
    p2(binary.times) << p2 - 1
    squares = p2.reduce().get(0) // 2
    if squares == 0:
        return 0
    uw_degrees = plus_second[degrees.dtype](v @ degrees).value * (deg - 1)
    denom = uw_degrees - deg * (deg - 1) - tri - squares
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
    # For each two neighbors u and w of a node:
    #   P2 = plus_pair(A @ A.T), without its diagonal    (which may take a lot of memory)
    #   tri = first(P2 & A).reduce_rowwise()             1 for u and 1 for w if they are joined
    #   squares = (P2 * (P2 - 1)).reduce_rowwise() / 2
    #   uw_count = degrees * (degrees - 1)               1 for u and 1 for w
    #   uw_degrees = plus_second(A @ degrees) * (degrees - 1)
    #   square_clustering = squares / (uw_degrees - uw_count - tri - squares)
    # The squares are from https://arxiv.org/pdf/2007.11111.pdf (sigma_12, c_4), and how many there
    # could be from equation 2 of https://arxiv.org/pdf/0710.0117v1.pdf.
    A, degrees = G.get_properties("offdiag degrees-")  # a square has four distinct nodes
    Asubset = A
    if ids is not None:
        v = vector_from_ids(ids, size=degrees.size)
        Asubset = binary.second(v & A).new(name="A_subset")
    D = degrees.diag(name="D")
    P2 = plus_pair(Asubset @ offdiag_transpose(G)).new(mask=~D.S, name="P2")

    # The sum of what is subtracted, first tri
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

    # P2 is by far the largest thing here, so make one more matrix of its size, not two
    squares = binary.times(P2 & P2).new().reduce_rowwise().new(name="squares")
    squares(binary.minus) << P2.reduce_rowwise()
    del P2
    squares(squares.V, replace) << binary.cdiv(squares, 2)  # Drop zeros

    denom = (degrees - 1).new(mask=squares.S, name="denom")
    neg_denom(binary.plus) << degrees * denom

    options = axb_options(denom.S, "dot")
    denom(binary.times, denom.S, **options) << plus_second(Asubset @ degrees)
    denom(binary.minus) << binary.plus(neg_denom & squares)
    # In a directed graph this can be 0 or less at a node that has squares
    denom << select.valuegt(denom, 0)
    return (squares / denom).new(name="square_clustering")


def generalized_degree(G, *, mask=None):
    """How many edges of each node are in no triangle, in one, in two and so on.

    An integer Matrix with a row for each node of an undirected graph: the entry in column `k` is
    the number of its edges that are in exactly `k` triangles, and a missing one is 0. `mask`, such
    as `v.S`, says which nodes to look at; by default all. Self-loops are ignored.
    """
    G = as_undirected_graph(G)
    A = offdiag_as_stored(G)
    Tri = Matrix(int, A.nrows, A.ncols, name="Tri")
    if mask is not None:
        Tri << binary.pair(G.get_property("degrees-", mask=mask) & A)  # only these rows
        Tri(Tri.S) << 0
    else:
        Tri(A.S) << 0
    Tri(Tri.S, binary.second, **axb_options(Tri.S, "dot")) << plus_pair(Tri @ A.T)
    rows, cols, vals = Tri.to_coo()
    # An edge of a graph of n nodes is in n - 2 triangles at most, the last column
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
    index = G._key_to_id[node]
    v = Vector(bool, len(G))
    v[index] = True
    return generalized_degree(G, mask=v.S)[index, :].new(name=f"generalized_degree_{index}")
