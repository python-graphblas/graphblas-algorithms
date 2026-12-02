from graphblas import Matrix, Vector, binary, indexunary, monoid, replace, select
from graphblas.semiring import any_plus, any_second

from .._helpers import checked_sum_type
from ..exceptions import GraphBlasAlgorithmException, Unbounded

__all__ = ["floyd_warshall", "floyd_warshall_predecessor_and_distance"]


def floyd_warshall(G, is_weighted=False):
    return floyd_warshall_predecessor_and_distance(G, is_weighted, compute_predecessors=False)[1]


def floyd_warshall_predecessor_and_distance(
    G, is_weighted=False, *, compute_predecessors=True, permutation=None, dtype=None
):
    """The predecessors, or None, and the distances between every pair of nodes.

    `dtype` is the distances' dtype: by default the values' own, or INT64 for integers, which
    raises IntegerOverflowError where a distance could reach 2**63.
    """
    # By using `offdiag` instead of `G._A`, we ensure that D will not become dense.
    # Dense D may be better at times, but not including the diagonal will result in less work.
    # Typically, Floyd-Warshall algorithms sets the diagonal of D to 0 at the beginning.
    # This is unnecessary with sparse matrices, and we set the diagonal to 0 at the end.
    # We also don't iterate over index `i` if either row i or column i are empty.
    # An undirected graph's distances are symmetric, so its upper triangle is enough; its
    # predecessors are not (the node before v on the way from u is not the node before u on
    # the way from v), so they need the full matrix.
    is_directed = G.is_directed()
    triangular = not is_directed and not compute_predecessors
    if triangular:
        A, nonempty_nodes = G.get_properties("U- degrees-")
    else:
        A, row_degrees, column_degrees = G.get_properties("offdiag row_degrees- column_degrees-")
        nonempty_nodes = binary.pair(row_degrees & column_degrees).new(name="nonempty_nodes")
    if permutation is not None:
        if len(permutation) != nonempty_nodes.size:
            raise GraphBlasAlgorithmException(
                "permutation must contain every node in G with no repeats."
            )
        A = A[permutation, permutation].new()
        if triangular:
            # The loop below reads the strict upper triangle, which a permutation scrambles.
            A << select.triu(binary.any(A | A.T), 1)
        nonempty_nodes = nonempty_nodes[permutation].new(name="nonempty_nodes")

    if dtype is None:
        # Integer distances, and NetworkX's integer zero on the diagonal, when no edge
        # value says otherwise.
        dtype = int if not is_weighted or A.nvals == 0 else checked_sum_type(G, "path")
    n = A.nrows
    D = Matrix(dtype, nrows=n, ncols=n, name="floyd_warshall_dist")
    if is_weighted:
        D << A
    else:
        D(A.S) << 1  # Like `D << unary.one[int](A)`
    del A
    Row = Matrix(dtype, nrows=1, ncols=n, name="Row")
    if triangular:
        Col = None
    else:
        Col = Matrix(dtype, nrows=n, ncols=1, name="Col")
    Outer = Matrix(dtype, nrows=n, ncols=n, name="Outer")
    if compute_predecessors:
        Mask = Matrix(bool, nrows=n, ncols=n, name="Mask")
        P = indexunary.rowindex(D).new(name="floyd_warshall_pred")
        if P.dtype == dtype:
            P_row = Row
        else:
            P_row = Matrix(P.dtype, nrows=1, ncols=n, name="P_row")
    else:
        Mask = P = P_row = None

    if is_weighted:
        _reject_negative_self_loop(G)
    # A negative cycle through two or more nodes shows first as a negative closed walk through the
    # node `i` being processed, `D[j][i] + D[i][j]`, the diagonal `Outer` would have; the loop
    # stops there. Until then every entry of `D` is a simple path's length, at most
    # `(n - 1) * max|w|`, which keeps every sum below within `checked_sum_type`'s bound; past a
    # negative cycle the entries would double at each node, past any bound.
    if is_weighted and G.get_property("has_negative_edges-"):
        Closed = Matrix(dtype, nrows=1, ncols=n, name="Closed")
    else:
        Closed = None
    for i in nonempty_nodes:
        Row << D[[i], :]
        if triangular:
            Row(binary.any) << D.T[[i], :]
            Col = Row.T
        else:
            Col << D[:, [i]]
        if Closed is not None:
            Closed << binary.plus(Col.T & Row)
            if Closed.reduce_scalar(monoid.min).get(0) < 0:
                raise Unbounded("Negative cycle detected.")
        Outer << any_plus(Col @ Row)  # Like `col.outer(row, binary.plus)`

        if not compute_predecessors:
            # It is faster (approx 10%-30%) to use a mask as is done below when computing
            # predecessors, but we choose to use less memory here by not using a mask.
            if triangular:
                D(binary.min) << select.triu(Outer, 1)
            else:
                D(binary.min) << select.offdiag(Outer)
        else:
            # Update Outer to only include off-diagonal values that will update D and P.
            if triangular:
                Mask << indexunary.triu(Outer, 1)
            else:
                Mask << indexunary.offdiag(Outer)
            Mask(binary.second) << binary.lt(Outer & D)
            Outer(Mask.V, replace) << Outer

            # Update distances; like `D(binary.min) << offdiag(any_plus(Col @ Row))`
            D(Outer.S) << Outer

            # Broadcast predecessors in P_row to updated values
            # Predecessors are only ever computed on the full matrix, so `Col` already
            # holds column i of D and supplies the structure this broadcast needs.
            P_row << P[[i], :]
            P(Outer.S) << any_second(Col @ P_row)
    del Outer, Mask, Col, Row, P_row, Closed

    if triangular:
        # Only distances came out of the triangle, and they are symmetric.
        D(binary.any) << D.T

    # Set diagonal values to 0 (this way seems fast).
    # The missing values are implied to be infinity, so we set diagonals explicitly to 0.
    diag_mask = Vector(bool, size=n, name="diag_mask")
    diag_mask << True
    Diag_mask = diag_mask.diag(name="Diag_mask")
    D(Diag_mask.S) << 0
    if compute_predecessors:
        # NetworkX records a node with a self-loop as its own predecessor.
        loops = G.get_property("diag")
        if loops.nvals:
            P(binary.any) << indexunary.index(loops).new(P.dtype).diag()

    return P, D


def _reject_negative_self_loop(G):
    """Raise Unbounded for a negative self-loop, as NetworkX does for any negative cycle from 3.7.

    NetworkX before 3.7 returns distances for such a graph instead; they mean nothing.

    NetworkX tests `dist[u][u] < 0`; `D` holds no diagonal, so a one-node cycle is read from the
    graph here, and a cycle through two or more nodes is found in the loop. A zero-weight cycle
    is not negative.
    """
    diag = G.get_property("diag")
    if diag.nvals > 0 and diag.reduce(monoid.min).get(0) < 0:
        raise Unbounded("Negative cycle detected.")
