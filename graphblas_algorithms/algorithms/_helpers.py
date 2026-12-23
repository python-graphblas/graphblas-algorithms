from collections.abc import Iterable
from numbers import Real

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, binary, dtypes, monoid, select, unary
from graphblas.core.matrix import TransposedMatrix
from graphblas.core.utils import output_type
from scipy.sparse import csr_array

from graphblas_algorithms import DiGraph, Graph
from graphblas_algorithms.classes._properties import as_sparse, check_real, new_sparse  # noqa: F401
from graphblas_algorithms.classes._utils import check_pairs, drop_unrequested_values, has_label

from .exceptions import ConvergenceFailure, NoPath

_ADVICE = (
    "which 64-bit integers cannot hold; NetworkX computes with Python integers. Convert the "
    "weights to float, or call with backend='networkx'."
)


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
        raise TypeError(f"Expected a Graph, a DiGraph or a graphblas Matrix; got {type(G)}")
    return G if weighted else drop_unrequested_values(G, None)


def as_undirected_graph(G, *, weighted=True, directed=None):
    """`as_graph` for an algorithm that has no meaning on directed graphs.

    `directed` names the function for those, if there is one.
    """
    if output_type(G) in {Matrix, TransposedMatrix} or isinstance(G, DiGraph):
        raise TypeError(
            "Expected an undirected graph. Pass Graph(A) if the matrix A is symmetric, or "
            "DiGraph(A).to_undirected() to ignore the direction of the edges, with "
            "`dup_op=graphblas.binary.plus` to add the weights of the two directions"
            + (f". For a directed graph there is {directed}" if directed else "")
        )
    return as_graph(G, weighted=weighted)


def as_directed_graph(G):
    """`as_graph` for an algorithm that has no meaning on undirected graphs."""
    G = as_graph(G)
    if not G.is_directed():
        raise TypeError("Expected a directed graph: a DiGraph or a graphblas Matrix")
    return G


def not_connected(G):
    """The error of a measure that needs a path from every node to every other, and found none."""
    from .components import is_connected, is_strongly_connected

    if (is_strongly_connected if G.is_directed() else is_connected)(G):
        return NoPath(
            "A weight is NaN. Such an edge is not used, and the others do not connect the graph"
        )
    if G.is_directed():
        return NoPath(
            "Some node cannot reach some other. ga.strongly_connected_components gives the parts "
            "of the graph in which each node reaches all the others"
        )
    return NoPath("The graph is not connected. ga.connected_components gives its parts")


def normalize(x, how):
    how = how.lower()
    if how == "l1":
        denom = x.reduce().get(0)
    elif how == "l2":
        denom = (x @ x).get(0) ** 0.5
        # The squares may be out of range, or so small that they lose digits, and the values not
        if not 1e-140 < denom < np.inf:
            x *= 1.0 / (unary.abs(x).new().reduce(monoid.max).get(0) or 1.0)
            denom = (x @ x).get(0) ** 0.5
    elif how == "linf":
        denom = x.reduce(monoid.max).get(0)
    else:
        raise ValueError(f"Unknown normalization method: {how}")
    try:
        x *= 1.0 / denom
    except ZeroDivisionError:  # pragma: no cover
        pass
    return x


def length(x):
    """The L2 norm of `x`, also where the squares are out of a float's range."""
    return (x @ normalize(x.dup(), "L2")).get(0)


def is_zero(x):
    """Whether `x` has no value but 0."""
    return (x @ x).get(0) == 0


class TotalChange(float):
    """A `tol` to compare the change itself with, as NetworkX does, and not its share of the sum."""


def step_change(xprev, x, tol):
    """The sum of `abs(xprev - x)`, over that of `abs(x)` unless `tol` is a TotalChange.

    The share means the same for a graph of any size, however the values are scaled. It is NaN once
    the values are too large to add up. This modifies `xprev`.
    """
    xprev << binary.minus(xprev | x)
    xprev << unary.abs(xprev)
    change = xprev.reduce().get(0)
    if change == 0 or isinstance(tol, TotalChange):
        return change
    xprev << unary.abs(x)
    total = xprev.reduce().get(0)
    if total == np.inf:
        return np.nan
    return change / total if total else np.inf


def is_answer(x, change, tol):
    """Whether an iteration may return `x`: the last `change` is below `tol`, and it is finite."""
    if tol is not None and (change is None or not change < tol):
        return False
    total = x.reduce() if output_type(x) is Vector else x.reduce_scalar()
    return bool(np.isfinite(total.new().get(0)))


def failure(G, max_iter, change=None, result=None, hint=None, *, needs_positive=False):
    """The ConvergenceFailure to raise, which says so if the edge weights can be the reason."""
    if not np.isfinite(G._A.to_coo(rows=False, columns=False)[2]).all():
        hint = "The edge weights must not be NaN or infinite"
    elif needs_positive and G.get_property("has_negative_edges+"):
        hint = "The edge weights must not be negative"
    return ConvergenceFailure(max_iter, change, result, hint)


def checked_sum_type(G, kind, *, count=1):
    """The type to add `G`'s values in where NetworkX adds them as they are.

    Integers and booleans are added in INT64, where a smaller type would wrap sooner. INT64
    still wraps silently at 2**63, and NetworkX's Python integers do not, so this raises
    OverflowError when the bound for `kind` reaches it:
    - "path": a length is a walk of at most `n` edges, and two lengths may be added, so `n`
      times the heaviest absolute value off the diagonal must stay below 2**62;
    - "sum": the absolute values, each counted up to `count` times, must sum to less than 2**63;
    - "pair": only two values are added or subtracted, so each must be below 2**62 in size.
    Other values never raise. They are added in FP64, or FC64 if complex, and a "pair" in its own
    type: in FP32, 0.1 + 0.2 is equal to 0.3, so paths would tie that do not, and a sum of ones
    stops at 2**24.
    """
    A = G._A
    if kind == "path":
        check_real(A, "The edge weights")
    if A.dtype.np_type.kind not in "biu":
        return A.dtype if kind == "pair" else float_type(A)
    if kind == "path":
        least, greatest = G.get_properties("min_element- max_element-")
        heaviest = max(-least.get(0), greatest.get(0))
        if A.nrows * heaviest >= 2**62:
            raise OverflowError(
                f"integer edge weights up to {heaviest} on {A.nrows} nodes could make a path "
                f"length reach 2**63, {_ADVICE}"
            )
    elif kind == "pair":
        least, greatest = G.get_properties("min_element+ max_element+")
        heaviest = max(-least.get(0), greatest.get(0))
        if heaviest >= 2**62:
            raise OverflowError(
                f"integer edge weights up to {heaviest} could differ by, or add up to, 2**63 or "
                "more, which 64-bit integers cannot hold. Convert the weights to float."
            )
    else:
        least, greatest = G.get_properties("min_element+ max_element+")
        heaviest = max(-least.get(0), greatest.get(0))
        # The cheap bound first: the absolute sum is needed only when it fails.
        if A.nvals * heaviest * count >= 2**63:
            total = G._cacheit("abs_sum+", _abs_sum, A)
            if total * count >= 2**63:
                times = f", counted up to {count} times," if count > 1 else ""
                raise OverflowError(
                    f"integer edge weights whose absolute values sum to {total:.4g}{times} "
                    f"could make a sum of them reach 2**63, {_ADVICE}"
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


def axb_options(mask, method="gustavson"):
    """Options for every product under a mask: `(B @ A).new(mask=mask, **axb_options(mask))`.

    SuiteSparse can loop forever if the mask is stored as a bitmap, or in full and read for its
    values, and is not complemented, and a row of `B` or `A` has more than 256 entries (seen in 9.3
    to 10.5, also for vectors, transposed matrices and `C(mask) << B @ A`). It is the hash method
    that does, so take another one.

    Pass "dot" for `A @ x`, but never for `x @ A`: with few entries in `x` it took 350 ms, not 1.5.
    Pass it too where `A` or `B` is about as full as the mask, or is the mask. There Gustavson's
    method is slower than SuiteSparse's own choice, and "dot" is slower where both are much sparser
    than the mask. The mask must not have pending changes, as they can turn it into a bitmap.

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


def check_size(G, x, name):
    """Raises ValueError unless `x` has a place, or if it is a Matrix a column, for each node."""
    what = "size" if output_type(x) is Vector else "ncols"
    if (n := getattr(x, what)) != len(G):
        raise ValueError(f"`{name}` has {what} {n}, but the graph has {len(G)} nodes")


def offdiag_as_stored(G):
    """The property "offdiag", but a bitmap if the graph is so full that it is stored as one.

    For `plus_pair` and `any_pair` as dot products. They read no value, and on a complete graph they
    are up to 8 times as fast with bitmaps.
    """
    return G.get_property("offdiag") if G.get_property("has_self_edges") else G._A


def check_not_option(nodes, name):
    """Refuse a number for `nodes`, which now comes where the option `name` did."""
    if isinstance(nodes, Real):
        hint = f"For {name}, give {name}={nodes!r}"
        raise TypeError(f"Expected a list of nodes; got {nodes!r}. {hint}")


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


def as_set(G, S, name="S"):
    """`S`, a Vector or None, with an entry for each node of the set that it stands for.

    False in a BOOL Vector is for a node not in the set, as in `(core_number(G) >= 3).new()`. Any
    other value, a distance of 0 for one, is for a node in it. `S` may be a Matrix of many sets.
    """
    if S is None:
        return S
    if output_type(S) not in {Vector, Matrix, TransposedMatrix}:
        raise TypeError(
            f"Expected a set of nodes as a Vector, G.list_to_vector(nodes); got {type(S)}"
        )
    check_size(G, S, name)
    if S.dtype != dtypes.BOOL:
        return S
    return select.valuene(S, False).new()  # not a mask, which `S.T` does not have


def scipy_graph(indptr, indices):
    """The graph of these CSR arrays, for `scipy.sparse.csgraph` functions that read no weight."""
    n = len(indptr) - 1
    # SciPy takes no other type of index.
    return csr_array(
        (np.ones(len(indices)), indices.astype(np.int32), indptr.astype(np.int32)), (n, n)
    )
