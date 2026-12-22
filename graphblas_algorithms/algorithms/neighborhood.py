from operator import index

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, agg, binary, dtypes, select, unary
from graphblas.core.matrix import TransposedMatrix
from graphblas.core.utils import output_type
from graphblas.semiring import plus_pair, plus_second, plus_times

from ..classes._utils import IdLabels
from ._helpers import as_graph, check_real

__all__ = ["node_similarity"]

# Rows are compared in chunks whose results may hold up to this many pairs, at about 50 bytes a
# pair while a chunk is worked on.
_PAIRS_PER_CHUNK = 2**22

# What a neighbor shared by two nodes adds to their similarity, given its own degree.
_SHARE = {
    "adamic_adar": lambda degree: 1.0 / np.log(degree),
    "resource_allocation": lambda degree: 1.0 / degree,
    "collaboration": lambda degree: 1.0 / (degree - 1),
}
_METHODS = ["jaccard", "overlap", "cosine", "shared", *_SHARE]


def node_similarity(G, method="jaccard", *, top_k=None, nodes=None):
    """How alike the neighbors of each two nodes are.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Compares the rows of the matrix: the out-neighbors of the nodes. A Matrix need not be
        square. Its rows may be users and its columns the items they chose.
    method : str
        With `a` and `b` the neighbors of two nodes:

        - "jaccard": the number in both, over the number in either
        - "overlap": the number in both, over the smaller of the two numbers
        - "cosine": the cosine of the angle between the two rows of weights
        - "shared": the number in both
        - "adamic_adar", "resource_allocation", "collaboration": the sum over those in both of
          `1 / log(d)`, `1 / d` or `1 / (d - 1)`, where `d` is how many nodes have that neighbor

        Only "cosine" reads the weights, and not where they are bools. Otherwise every entry of a
        Matrix is a neighbor, whatever its value, even 0.
    top_k : int, optional
        Keep the `top_k` most similar nodes of each node, or all if there are fewer; of equals,
        those of smallest row number. By default every similar pair is kept, which can be nearly
        every pair where some node is a neighbor of most.
    nodes : list of nodes, optional
        Compare only these with every node, which is much faster if they are few. By default all.

    Returns
    -------
    Matrix
        A row and a column for each node of `G`; with `nodes`, only the rows, row `i` for
        `nodes[i]`. An entry for each two nodes that share a neighbor; a missing entry is 0, and
        that of a node and itself is left out. The values are integers for "shared" and floats
        otherwise. For row `i` by name, use `G.vector_to_nodemap(S[i, :].new())`.

    Notes
    -----
    The time is that of comparing each two nodes for each neighbor they share, the sum of the
    squares of the numbers of nodes that have each neighbor.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {', '.join(_METHODS)}; got {method!r}")
    if top_k is not None and index(top_k) < 1:
        raise ValueError(f"top_k must be at least 1; got {top_k}")
    if isinstance(G, TransposedMatrix):
        G = G.new()
    if output_type(G) is Matrix:
        # As in a graph, bools only say which entries exist
        B = unary.one[int](G).new() if G.dtype == dtypes.BOOL else G
        BT = B.T.new()
        key_to_id = IdLabels(B.nrows)
    else:
        G = as_graph(G, values=method == "cosine")
        B = G._A
        BT = G.get_property("AT")
        key_to_id = G._key_to_id
    n = B.nrows
    sizes = _count_rows(B)
    degrees = _count_rows(BT)
    if method == "cosine":
        check_real(B, "The weights")
        B = B.dup(float)
        inverse = (1.0 / B.reduce_rowwise(agg.L2norm).new().select("!=", 0)).new()
        B = binary.times(inverse & B).new()
        BT = binary.times(BT.dup(float) & inverse).new()
        semiring = plus_times[float]
    elif method in _SHARE:
        # A neighbor of one node is shared by no two, whatever its share.
        with np.errstate(divide="ignore"):
            share = Vector.from_dense(_SHARE[method](np.maximum(degrees.to_dense(), 1)))
        BT = binary.first[float](share & BT).new()
        semiring = plus_second[float]
    else:
        semiring = plus_pair[int]

    row_sizes = sizes
    ids = np.arange(n)
    if nodes is not None:
        ids = np.array([key_to_id[node] for node in nodes], int)
        B = B[ids, :].new()
        row_sizes = sizes[ids].new()
    itself = Matrix.from_coo(np.arange(len(ids)), ids, True, nrows=len(ids), ncols=n)
    # A row is compared with one row for each node that shares each of its neighbors.
    pairs = plus_second[int](B @ degrees).new()
    chunks = []
    for start, stop in _chunks(np.minimum(pairs.to_dense(0), n)):
        not_itself = ~itself[start:stop, :].new().S
        C = semiring(B[start:stop, :].new() @ BT).new(mask=not_itself)
        if method in {"jaccard", "overlap"}:
            C = _relative(C, row_sizes[start:stop].new(), sizes, method)
        chunks.append(C if top_k is None else _largest(C, top_k))
    if not chunks:
        return Matrix(int if method == "shared" else float, len(ids), n)
    return gb.ss.concat([[C] for C in chunks], name="node_similarity")


def _count_rows(A):
    counts = A.reduce_rowwise(agg.count).new(int)
    counts(~counts.S) << 0
    return counts


def _chunks(pairs):
    """Yield `(start, stop)` for runs of rows, each with few enough `pairs` or a single row."""
    totals = np.cumsum(pairs)
    start = done = 0
    while start < len(pairs):
        stop = max(start + 1, int(np.searchsorted(totals, done + _PAIRS_PER_CHUNK, side="right")))
        yield start, stop
        start = stop
        done = totals[stop - 1]


def _relative(shared, row_sizes, sizes, method):
    row_size = binary.first(row_sizes & shared).new()
    if method == "overlap":
        return binary.truediv(shared & binary.min(row_size & sizes).new()).new()
    either = binary.minus(binary.plus(row_size & sizes).new() & shared).new()
    return binary.truediv(shared & either).new()


def _largest(C, k):
    """The `k` largest entries of each row of `C`, the first of equals."""
    values, columns = C.ss.sort(binary.gt)
    rows, _, columns = select.colle(columns, k - 1).new().to_coo()
    values = select.colle(values, k - 1).new().to_coo()[2]
    return Matrix.from_coo(rows, columns, values, C.dtype, nrows=C.nrows, ncols=C.ncols)
