import functools
import inspect
from collections.abc import Iterable

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, dtypes, monoid, select, unary
from graphblas.core.matrix import TransposedMatrix
from graphblas.core.utils import output_type
from scipy.sparse import csr_array

from graphblas_algorithms import DiGraph, Graph
from graphblas_algorithms.classes._labels import check_pairs, has_label
from graphblas_algorithms.classes._properties import (  # noqa: F401
    as_sparse,
    check_real,
    new_sparse,
    rowwise,
)
from graphblas_algorithms.classes._values import TWO_WEIGHTS, drop_unrequested_values
from graphblas_algorithms.classes.graph import _way_in

from ._chunks import check_dense

_ADVICE = "which 64-bit integers cannot hold. Convert the weights to float."


def as_graph(G, *, weighted=True):
    """`G` as the algorithms read it: a Matrix as a DiGraph, `G[i, j]` being the edge i -> j.

    Its values are the weights to use, 1 for each edge of a graph without a weight. With
    `weighted=False`, they are 1 for each edge of any graph.
    """
    if isinstance(G, TransposedMatrix):  # `A.T`, the edges the other way round
        G = G.new()
    if output_type(G) is Matrix:
        G = DiGraph(G)
    elif not isinstance(G, Graph):
        way = _way_in(Graph if hasattr(G, "is_directed") else DiGraph, G)
        raise TypeError(f"Expected a Graph, a DiGraph or a graphblas Matrix; {way}")
    return G if weighted else drop_unrequested_values(G, None)


def as_undirected_graph(G, *, weighted=True, directed=""):
    """`as_graph` for an algorithm that has no meaning on directed graphs.

    `directed` is a sentence for the error that names what there is for those.
    """
    if output_type(G) in {Matrix, TransposedMatrix} or isinstance(G, DiGraph):
        raise TypeError(
            f"Expected an undirected graph. {directed}Pass `Graph(A)` for a symmetric matrix A, or "
            "`G.to_undirected()`, in which a one-way edge goes both ways. If the two directions "
            f"have different weights, also pass {TWO_WEIGHTS}"
        )
    return as_graph(G, weighted=weighted)


def as_directed_graph(G, *, weighted=True):
    """`as_graph` for an algorithm that has no meaning on undirected graphs."""
    G = as_graph(G, weighted=weighted)
    if not G.is_directed():
        raise TypeError(
            "Expected a directed graph: a DiGraph or a graphblas Matrix. In a Graph every edge "
            "goes both ways. `ga.DiGraph.from_edges` makes a graph of edges that go one way"
        )
    return G


def check_not_negative(G, sign="+"):
    """Refuse negative weights, and complex ones, where a weight is a share, a chance or a vote.

    With the sign "-", those of self-loops may be negative.
    """
    if G.get_property(f"has_negative_edges{sign}"):
        raise ValueError(
            "The weights must not be negative here. Leave those edges out, or use the absolute "
            "values of the weights, `G.with_matrix(abs(G.matrix))`"
        )


def no_negative_weights(func):
    """Let `func`, which has a `weighted`, refuse negative weights; see `check_not_negative`.

    NetworkX's functions give a number for them. So that they still do, their wrappers call
    `func.unchecked`, which is `func` as it is written.
    """
    default = inspect.signature(func).parameters["weighted"].default

    @functools.wraps(func)
    def checked(G, *args, **kwargs):
        if kwargs.get("weighted", default):
            G = as_graph(G)
            if G._A.dtype.np_type.kind != "c":  # which have no sign, and mean something to some
                check_not_negative(G)
        return func(G, *args, **kwargs)

    checked.unchecked = func
    return checked


def checked_sum_type(G, kind, *, count=1):
    """The type to add `G`'s values in where NetworkX adds them as they are.

    Integers and booleans are added in INT64, where a smaller type would wrap sooner. INT64
    still wraps silently at 2**63, and NetworkX's Python integers do not, so this raises
    OverflowError when the bound for `kind` reaches it:
    - "path": a length is a walk of at most `n` edges, and two lengths may be added, so `n`
      times the heaviest absolute value off the diagonal must stay below 2**62;
    - "sum": the absolute values, each counted up to `count` times, must sum to less than 2**63;
    - "pair": only two values are added or subtracted, so each must be below 2**62 in size;
    - "product": two values are multiplied, so the square of each must be below 2**63.
    Other values never raise. They are added in FP64, or FC64 if complex, and two values in their
    own type: in FP32, 0.1 + 0.2 is equal to 0.3, so paths would tie that do not, and a sum of ones
    stops at 2**24.
    """
    A = G._A
    if kind == "path":
        check_real(A, "The edge weights")
    if A.dtype.np_type.kind not in "biu":
        return A.dtype if kind in {"pair", "product"} else float_type(A)
    # No shortest path has a self-loop
    names = "min_element- max_element-" if kind == "path" else "min_element+ max_element+"
    least, greatest = G.get_properties(names)
    heaviest = max(-least.get(0), greatest.get(0))
    if kind == "path" and A.nrows * heaviest >= 2**62:
        raise OverflowError(
            f"integer edge weights up to {heaviest} on {A.nrows} nodes could make a path length "
            f"reach 2**63, {_ADVICE}"
        )
    if kind == "pair" and heaviest >= 2**62:
        raise OverflowError(
            f"integer edge weights up to {heaviest} could differ by, or add up to, 2**63 or more, "
            f"{_ADVICE}"
        )
    if kind == "product" and heaviest**2 >= 2**63:
        raise OverflowError(
            f"integer edge weights up to {heaviest} could have a product of 2**63 or more, "
            f"{_ADVICE}"
        )
    # The cheap bound first: the absolute sum is needed only when it fails.
    if kind == "sum" and A.nvals * heaviest * count >= 2**63:
        total = G._cacheit("abs_sum+", _abs_sum, A)
        if total * count >= 2**63:
            times = f", counted up to {count} times," if count > 1 else ""
            raise OverflowError(
                f"integer edge weights whose absolute values sum to {total:.4g}{times} could make "
                f"a sum of them reach 2**63, {_ADVICE}"
            )
    return dtypes.INT64


def _abs_sum(A):
    """The sum of `A`'s absolute values, exact unless it is past about 1.5 * 2**63.

    UINT64 holds each absolute value (2**63 too) and, below 2**64, their sum exactly. The FP64
    sum, never off by a quarter of itself, says whether the sum is that small, and otherwise
    stands in for it: near enough to compare with 2**63.
    """
    U = unary.abs(A).new(dtypes.UINT64)
    approx = U.reduce_scalar(monoid.plus[dtypes.FP64]).get(0)
    if approx >= 1.5 * 2**63:
        return int(approx)
    return U.reduce_scalar(monoid.plus).get(0)


def undirected_degrees(G):
    """Each node's degree in an undirected graph, a self-loop counted at both of its ends.

    A node with no edges has no entry.
    """
    degrees = G.get_property("degrees+")
    if G.get_property("has_self_edges"):
        # the matrix holds one diagonal entry per self-loop
        degrees = (degrees + unary.one[int](G.get_property("diag"))).new()
    return degrees


def float_type(x):
    """The type to add and multiply `x`'s values in where the answer is a float.

    Integers wrap at 2**63, so they and booleans (True counts as 1) go to FP64; complex values
    keep their imaginary parts in FC64.
    """
    return dtypes.FC64 if x.dtype.np_type.kind == "c" else dtypes.FP64


def writable(values):
    """The array `values`, or a copy if it is read-only, as GraphBLAS gives equal values."""
    return np.require(values, requirements="W")


def to_array(A, fill_value=0, dtype=None):
    """The Matrix `A` as an array that can be written to, or MemoryError if it surely does not fit.

    For a sparse `A` there are two such arrays for a while, and one that is not sparse is as large.
    """
    dtype = A.dtype.np_type if dtype is None else np.dtype(dtype)
    check_dense(*A.shape, 2 * dtype.itemsize)
    return writable(A.to_dense(fill_value, dtype))


def axb_options(mask, method="gustavson"):
    """Options for every product under a mask: `(B @ A).new(mask=mask, **axb_options(mask))`.

    SuiteSparse:GraphBLAS can loop forever if the mask is stored as a bitmap, or in full and read
    for its values, and is not complemented, and a row of `B` or `A` has more than 256 entries (seen
    in 7.4 to 10.5, also for vectors, transposed matrices and `C(mask) << B @ A`). It is the hash
    method that does, so take another one.

    This trusts a mask that is stored as sparse. So such a mask must be stored by row if the output
    is, or by column if the output is, or be `B` itself. Otherwise SuiteSparse:GraphBLAS uses a copy
    that is. The copy is a bitmap if the mask is more than 40 percent full, and with 64 rows or
    columns or fewer from 4 to 30 percent on: see `gb.ss.config["bitmap_switch"]`.

    Pass "dot" for `A @ x`, but never for `x @ A`: with few entries in `x` it took 350 ms, not 1.5.
    Pass it too where `A` or `B` is about as full as the mask, or is the mask. There Gustavson's
    method is slower than the choice of SuiteSparse:GraphBLAS, and "dot" is slower where both are
    much sparser than the mask. The mask must not have pending changes, which can make it a bitmap.

    `reduce_rowwise` and `reduce_columnwise` are products too, and ignore the option: mask what they
    return instead.
    """
    if mask.complement or gb.backend != "suitesparse":
        return {}
    is_sparse = mask.parent.ss.format.startswith(("sparse", "csr", "csc", "hyper"))
    return {} if is_sparse else {"axb_method": method}


def check_argument(G, x, name, kind=Vector):
    """Raises unless `x`, the argument called `name`, is a Vector or a Matrix that fits `G`."""
    if output_type(x) not in ({Vector} if kind is Vector else {Matrix, TransposedMatrix}):
        wanted = (
            "a Vector with a value for each node, as from G.dict_to_vector"
            if kind is Vector
            else "a graphblas Matrix"
        )
        raise TypeError(f"`{name}` must be {wanted}; got {type(x)}")
    check_size(G, x, name)


def check_size(G, x, name, axis="ncols"):
    """Raises ValueError unless `x`, along `axis` if it is a Matrix, has a place for each node."""
    what = "size" if output_type(x) is Vector else axis
    if (n := getattr(x, what)) != len(G):
        raise ValueError(f"`{name}` has {what} {n}, but the graph has {len(G)} nodes")


def offdiag_as_stored(G):
    """The property "offdiag", but a bitmap if the graph is so full that it is stored as one.

    For `plus_pair` and `any_pair` as dot products. They read no value, and on a complete graph they
    are up to 8 times as fast with bitmaps.
    """
    return G.get_property("offdiag") if G.get_property("has_self_edges") else G._A


# What takes several nodes, by the direction of the paths
_TAKES_SEVERAL = {
    "out": "`bfs_layers` searches from all of them at once, `lengths_and_paths` gives paths from "
    "the nearest one, and `distances` the length for each source and target",
    "in": "`distance_to` gives the length to the nearest one, and `distances` with `targets=` "
    "to each",
}


def node_id(G, node, name="source", direction="out"):
    """The row number of `node`, for the argument `name`, which takes one node.

    `direction` is "in" if the paths lead to the node. The error names functions that go that way.
    """
    try:
        return G._key_to_id[node]
    except TypeError:  # unhashable
        raise TypeError(
            f"`{name}` is one node; got a {type(node).__name__}. For several, "
            f"{_TAKES_SEVERAL[direction]}"
        ) from None


def as_labels(G, nodes):
    """`nodes` as a list of labels, for what needs its length or a part of it."""
    if nodes is None or isinstance(nodes, list):
        return nodes
    return G.list_to_keys(G.list_to_ids(nodes))


def rows_of_pairs(G, u, v):
    """The row numbers of pairs of nodes, `u[k]` and `v[k]`: two arrays, or two numbers.

    One label is paired with each node of a list. If it is `u`, its row stays a number.
    """
    rows, others = _rows(G, u), _rows(G, v)
    if np.ndim(rows) and np.ndim(others):
        check_pairs(u=u, v=v)
        if len(rows) != len(others):
            raise ValueError(f"u has {len(rows)} nodes and v has {len(others)}")
    elif np.ndim(rows):
        others = np.full(len(rows), others)
    return rows, others


def _rows(G, nodes):
    """The row of one label, which a tuple can be too, as in `nx.grid_2d_graph`, or an array."""
    many = isinstance(nodes, Iterable) and not isinstance(nodes, str)
    if many and not has_label(G._key_to_id, nodes):
        return G.list_to_ids(nodes)
    return G._key_to_id[nodes]


def as_set(G, S, name="S", *, many=False):
    """`S`, a Vector or None, with an entry for each node of the set that it stands for.

    False in a BOOL Vector is for a node not in the set, as in `(core_number(G) >= 3).new()`. Any
    other value, a distance of 0 for one, is for a node in it. With `many`, `S` may also be a Matrix
    with a row for each set, for a function that has an answer for each and not one for them all.
    """
    if S is None:
        return S
    if output_type(S) not in ({Vector, Matrix, TransposedMatrix} if many else {Vector}):
        raise TypeError(
            f"Expected a set of nodes as a Vector, G.list_to_vector(nodes); got {type(S)}"
        )
    check_size(G, S, name)
    if S.dtype == dtypes.BOOL:
        return select.valuene(S, False).new()  # not a mask, which `S.T` does not have
    return S.new() if output_type(S) is TransposedMatrix else S


def as_memberships(G, S):
    """`S`, which counts how many times each community names each node, without its zeros.

    `S` is node by community, and may be BOOL. The counts become wide enough to add up. Or it is a
    Vector with the label of each node's community. Those are then in increasing order.
    """
    if output_type(S) not in {Vector, Matrix, TransposedMatrix}:
        raise TypeError(
            f"Expected a node-by-community Matrix, or a Vector with the label of each node's "
            f"community; got {type(S)}"
        )
    check_size(G, S, "S", "nrows")
    if output_type(S) is Vector:
        nodes, labels = S.to_coo()
        if labels.dtype.kind == "f" and (scores := labels != np.floor(labels)).any():
            raise ValueError(
                "Expected the label of each node's community, and a label is a whole number; got "
                f"{labels[scores][0]}"
            )
        names, community = np.unique(labels, return_inverse=True)
        return Matrix.from_coo(nodes, community, 1, nrows=S.size, ncols=max(len(names), 1))
    dtype = dtypes.unify(S.dtype, dtypes.INT64)
    if S.nvals == 0:  # SuiteSparse:GraphBLAS 10.5 may give each node a sum over no communities
        return Matrix(dtype, S.nrows, max(S.ncols, 1))
    return select.valuene(S, 0).new(dtype)


def scipy_graph(indptr, indices):
    """The graph of these CSR arrays, for `scipy.sparse.csgraph` functions that read no weight."""
    n = len(indptr) - 1
    # Older releases of SciPy take no other type of index
    return csr_array(
        (np.ones(len(indices)), indices.astype(np.int32), indptr.astype(np.int32)), (n, n)
    )
