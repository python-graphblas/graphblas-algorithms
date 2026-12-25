import numpy as np
from graphblas import Matrix, Vector, binary, dtypes, monoid, select, unary
from graphblas.semiring import plus_times

from ..algorithms._chunks import check_dense
from ..algorithms._elimination import take_out_nodes
from ..algorithms._helpers import (
    as_directed_graph,
    as_graph,
    float_type,
    no_negative_weights,
    to_array,
    writable,
)
from ..algorithms._linear import multiply, solve
from ..algorithms.components import is_strongly_connected
from ..algorithms.dag import is_aperiodic
from ..algorithms.exceptions import GraphBlasAlgorithmException
from ..algorithms.link_analysis import google_matrix
from .graphmatrix import adjacency_matrix

__all__ = [
    "directed_laplacian_matrix",
    "laplacian_matrix",
    "magnetic_laplacian_matrix",
    "normalized_laplacian_matrix",
]

_AFFORDABLE = 4000  # nodes: to take them out one by one takes a second
_HIDDEN = (
    "Rounding hides how often the walk is at each node: some are visited too rarely for a float, "
    "or some parts of the graph hardly lead to each other, or alpha is almost 1, or there are "
    "negative weights"
)


def row_sums(A):
    """The sum of each row, for a result that is a float: integers could wrap at 2**63."""
    return A.reduce_rowwise(monoid.plus[float_type(A)]).new(name="d")


def _laplacian(d, A, name):
    D = d.diag(name="D")
    return binary.minus[d.dtype](D | A, left_default=0, right_default=0).new(name=name)


def laplacian_matrix(G, nodes=None, *, weighted=True):
    """The matrix `D - A`, where the diagonal matrix `D` holds the sum of each row of `A`.

    `A` is the `adjacency_matrix` for the same arguments, so the sums are of weights, or out-degrees
    if not `weighted`, and edges to nodes that are not among `nodes` do not count. A missing entry
    is 0. The type is INT64 if the weights are integers, and otherwise FP64, or FC64 if complex.
    Weights may be negative, but then so may eigenvalues. For a directed graph it is not symmetric:
    see `directed_laplacian_matrix` and `magnetic_laplacian_matrix`.

    Raises OverflowError if the absolute values of the integers in a row add up to about 2**63.
    """
    G = as_graph(G, weighted=weighted)
    A = adjacency_matrix(G, nodes, weighted=weighted)
    if A.dtype.np_type.kind not in "biu":
        return _laplacian(row_sums(A), A, "laplacian_matrix")
    ends = [] if G._weight is None else G.get_properties("min_element+ max_element+")
    heaviest = max((abs(x.get(0)) for x in ends), default=1)
    if A.ncols * heaviest >= 2**63:  # or else no row can reach it
        # No entry of a row is greater than this sum, rounded by less than a thousandth of itself.
        greatest = row_sums(unary.abs[dtypes.FP64](A).new()).reduce(monoid.max).get(0)
        if greatest >= 0.999 * 2**63:
            raise OverflowError(
                f"The absolute values of the integers in one row add up to {greatest:.4g}, but the "
                "result has 64-bit integers, which end at 2**63. Convert the weights to float."
            )
    d = A.reduce_rowwise(monoid.plus[dtypes.INT64]).new(name="d")
    return _laplacian(d, A, "laplacian_matrix")


@no_negative_weights
def directed_laplacian_matrix(
    G, nodes=None, *, walk_type=None, alpha=0.95, normalized=True, weighted=True
):
    """The symmetric Laplacian of a directed graph, from where a random walk is in the long run.

    `P` has the chance that the walk goes from the node of the row to that of the column in one
    step, and the diagonal matrix `D` how often it is at each node. The result is
    `D - (D @ P + P.T @ D) / 2` or, if `normalized`, `D**-0.5` times that times `D**-0.5` (Chung,
    2005). The walk takes each outgoing edge as often as its weight says.

    This is for small graphs, or for few `nodes`, as the result of a "pagerank" walk has all
    `n**2` entries, and that is the walk if `G` is not strongly connected. For up to 4,000 nodes,
    nearly all digits are right. For more, three are certain, and usually there are many more.

    Parameters
    ----------
    G : DiGraph or Matrix
        An undirected `Graph` raises TypeError.
    nodes : list of labels or Vector, optional
        The nodes to take, as in `adjacency_matrix`. Edges to other nodes are left out.
    walk_type : {"random", "lazy", "pagerank"}, optional
        "random" always takes an edge, and "lazy" stays where it is half of the time. The nodes
        must be strongly connected for these two. "pagerank" is the walk of `google_matrix`, for any
        graph. By default it is "pagerank" if `G` is not strongly connected, "random" if it is and
        also `is_aperiodic`, and else "lazy".
    alpha : float
        How often the "pagerank" walk takes an edge. Otherwise it goes to a random node.
    normalized : bool
        Whether to divide each entry by the square roots of its two nodes' parts in `D`.
    weighted : bool
        Whether to use the weights, or 1 for every edge. A weight of 0 is as no edge.

    Returns
    -------
    Matrix
        Floats. A missing entry is 0.

    Raises
    ------
    GraphBlasAlgorithmException
        If the nodes are not strongly connected and `walk_type` needs that.
    ValueError
        If a weight is negative, or if a node is visited too rarely for a float. With more than
        4,000 nodes or an `alpha` of almost 1, also if parts of the graph hardly lead to each other,
        so that three digits of the result are not certain.
    """
    G = as_directed_graph(G, weighted=weighted)
    G = G.with_matrix(select.valuene(G._A, 0).new())
    if walk_type is None:
        if not is_strongly_connected(G):
            walk_type = "pagerank"
        else:
            walk_type = "random" if is_aperiodic(G) else "lazy"
    elif walk_type not in {"random", "lazy", "pagerank"}:
        raise ValueError(f'walk_type must be "random", "lazy" or "pagerank"; got {walk_type!r}')
    A = adjacency_matrix(G, nodes, weighted=weighted, dtype=float)
    A.name = "directed_laplacian_matrix"
    n = A.nrows
    if n == 0:
        return A
    P = (unary.minv(row_sums(A)).new() * A).new()
    if walk_type == "pagerank":
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be between 0 and 1; got {alpha}")
        check_dense(n, n, 52)  # as measured
        # Each node gets the same from where the walk goes to a random node, whatever that is
        visits = _solve((P.T * alpha).new(), np.ones(n))
        P = google_matrix.unchecked(A, alpha=alpha, weighted=True)
    else:
        if A.nvals == 0 or not is_strongly_connected(A):
            raise GraphBlasAlgorithmException(
                f'A "{walk_type}" walk needs nodes that are strongly connected by edges whose '
                'weight is not 0. `walk_type="pagerank"` is for any graph'
            )
        visits = _visits(P)
    visits /= visits.sum()
    if not visits.min() > 0:  # or NaN
        raise ValueError(_HIDDEN)
    d = Vector.from_dense(visits)
    if normalized:
        root = unary.sqrt(d).new()
        P = plus_times(P @ unary.minv(root).new().diag()).new()
        flow = (root * P).new()
        d << 1
    else:
        flow = (d * P).new()
    # Exactly symmetric, as `a + b` is `b + a`
    L = _laplacian(d, (binary.plus(flow | flow.T) / 2).new(), "directed_laplacian_matrix")
    # A step that stays is as no step, so half of them only halve the result
    return (L / 2).new(name=L.name) if walk_type == "lazy" else L


def _visits(P):
    """How often a walk with the chances `P` is at each node in the long run, beside the others."""
    if (n := P.nrows) <= _AFFORDABLE:
        W = to_array(P)
        sums = take_out_nodes(W)
        visits = np.ones(n)
        with np.errstate(all="ignore"):
            for k in range(1, n):
                visits[k] = visits[:k] @ W[:k, k] / sums[k]
            # Numbers on the way can be as small as this, whatever the order of the nodes, and the
            # least that a float holds have few digits
            least = unary.abs(P).new().reduce_scalar(monoid.min).new().get(0)
            if not visits.min() / visits.sum() * least > 1e-290:
                raise ValueError(_HIDDEN)
        return visits
    # For each time at a node where it often is, as it is after some steps from anywhere. Beside one
    # where it hardly is, the others would be so large that rounding hides them.
    chance = np.ones(n)
    for _ in range(50):
        chance = (chance + multiply(P.T, chance)) / 2
    often = chance.argmax()
    rows, cols, values = P.to_coo()
    others = (rows != often) & (cols != often)
    into = Matrix.from_coo(cols[others], rows[others], values[others], nrows=n, ncols=n)
    start = writable(P[often, :].new().to_dense(0.0))
    start[often] = 1
    return _solve(into, start)


def _solve(into, start):
    """The `x` with `x = into @ x + start`, or an error if three digits of each are not certain.

    No number in `into` or `start` is negative, so none in the answer is.
    """
    try:
        visits = solve(into, start)
        more = None if visits is None else solve(into, visits)
    except np.linalg.LinAlgError:
        raise ValueError(_HIDDEN) from None
    if visits is None:
        raise GraphBlasAlgorithmException(
            "The walk takes too long to get around, and with so many nodes it would take too much "
            'memory to find where it is in the long run. `walk_type="pagerank"` is easier'
        )
    if more is None or not (visits.min() > 0 and more.min() > 0):  # or NaN
        raise ValueError(_HIDDEN)
    with np.errstate(all="ignore"):
        # What is wrong at each node, as a share of its value, with some for what rounding hides.
        # On the way to the others, it grows by `more / visits` at most.
        wrong = np.abs(multiply(into, visits) + start - visits) / visits + 4 * np.finfo(float).eps
        grows = more / visits
        # `more` may be wrong too. These are 1 if it is right, and else it is still such a bound if
        # it is divided by the least of them.
        enough = (more - multiply(into, more)) / visits
        if not (enough.min() > 0.5 and wrong.max() * grows.max() / enough.min() <= 1e-3):
            raise ValueError(_HIDDEN)
    return visits


def magnetic_laplacian_matrix(G, nodes=None, *, q=0.25, normalized=False, weighted=True):
    """The Hermitian Laplacian `D - H` of a directed graph, which holds edge directions as phases.

    `A` is the `adjacency_matrix` without self-loops, and `W = (A + A.T) / 2`.
    An entry of `H` is that of `W` times `exp(2j * pi * q)` for an edge from row to column only,
    times `exp(-2j * pi * q)` for one from column to row only, and unchanged where there are edges
    both ways. `D` holds on its diagonal the sum of the absolute values of each row of `W`.

    Parameters
    ----------
    G : DiGraph or Matrix
        An undirected `Graph` raises TypeError.
    nodes : list of labels or Vector, optional
        The nodes to take, as in `adjacency_matrix`. Edges to other nodes are left out.
    q : float, optional
        The phase of a one-way edge as a part of a full turn, from 0 to 0.5. With 0, directions
        do not count.
    normalized : bool, optional
        Whether to divide each entry by the square roots of its two nodes' degrees. The diagonal
        of the result is then 1 for every node, also for one without edges.
    weighted : bool, optional
        Whether to read the weights, or take 1 for every edge. Weights may be negative: `D` adds
        their absolute values. With complex weights the result is not Hermitian.

    Returns
    -------
    Matrix
        FC64. A missing entry is 0.

    Raises
    ------
    ValueError
        If `q` is not from 0 to 0.5.
    """
    G = as_directed_graph(G, weighted=weighted)
    if not 0 <= q <= 0.5:
        raise ValueError("Parameter q must be a value between 0 and 0.5")
    A = adjacency_matrix(G, nodes, weighted=weighted)
    # Halve before adding, so that two huge weights do not overflow
    half = binary.times(A.select("offdiag"), 0.5).new(dtype=float_type(A))
    back = half.T.new()
    W = binary.plus(half | back).new()
    phase = np.exp(2j * np.pi * q).item()
    H = W.dup(dtypes.FC64)
    forward = half.dup(mask=~back.S)
    H(forward.S) << binary.times(W, phase)
    H(forward.T.new().S) << binary.times(W, phase.conjugate())
    d = unary.abs(W).new().reduce_rowwise(monoid.plus).new(dtype=dtypes.FC64, name="d")
    if not normalized:
        D = d.diag(name="D")
    else:
        # As in `normalized_laplacian_matrix`, but the diagonal is 1 for every node
        d_invsqrt = unary.sqrt(d.select("!=", 0).new()).new(name="d_invsqrt")
        d_invsqrt << unary.minv(d_invsqrt)
        D_invsqrt = d_invsqrt.select("!=", 0).new().diag(name="D_invsqrt")
        H = plus_times(D_invsqrt @ H).new()
        H << plus_times(H @ D_invsqrt)
        D = Vector.from_scalar(1, W.nrows, dtypes.FC64).diag(name="D")
    return binary.minus(D | H, left_default=0, right_default=0).new(
        name="magnetic_laplacian_matrix"
    )


@no_negative_weights
def normalized_laplacian_matrix(G, nodes=None, *, weighted=True):
    """The Laplacian `D - A`, each entry divided by the square roots of its two nodes' degrees.

    That is `D**-0.5 @ (D - A) @ D**-0.5`, a float Matrix in which a missing entry is 0. The row and
    column of a node whose degree is 0 are empty. The arguments are those of `laplacian_matrix`, but
    ValueError is raised if a weight is negative.
    """
    A = adjacency_matrix(G, nodes, weighted=weighted)
    d = row_sums(A)
    # A node whose weights sum to zero or inf is left out of the scaling, which zeroes its row and
    # column; NetworkX takes its 1 / sqrt(0) as 0.
    d_invsqrt = unary.sqrt(d.select("!=", 0).new()).new(name="d_invsqrt")
    d_invsqrt << unary.minv(d_invsqrt)
    d_invsqrt << d_invsqrt.select("!=", 0)
    # Not `d_invsqrt.outer(d_invsqrt)` masked by A: that takes time quadratic in the nodes.
    D_invsqrt = d_invsqrt.diag(name="D_invsqrt")
    L = plus_times(D_invsqrt @ _laplacian(d, A, "L")).new(name="normalized_laplacian_matrix")
    L << plus_times(L @ D_invsqrt)
    return L
