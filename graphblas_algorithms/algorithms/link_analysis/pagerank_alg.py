import numpy as np
from graphblas import Matrix, Vector, binary, monoid, unary
from graphblas.core.matrix import TransposedMatrix
from graphblas.core.utils import output_type
from graphblas.semiring import plus_second, plus_times

from graphblas_algorithms import Graph

from .._helpers import as_graph, check_real
from ..exceptions import ConvergenceFailure

__all__ = ["google_matrix", "pagerank", "personalized_pagerank"]


def nonzero_out_weight_sums(A):
    """Each node's out-weights summed in floats; a node whose sum is zero has no entry.

    NetworkX treats such a node as dangling, as it does a node with no out-edges.
    """
    # In floats: an integer sum can pass 2**63, and the out-weights are only divided.
    sums = A.reduce_rowwise(monoid.plus[float]).new()
    return sums.select("!=", 0).new(name="out_weight_sums")


def _flow(G):
    """What moves rank along the edges: `(AT, share, semiring)`.

    A step sends node `i`'s rank to its out-neighbors in proportion to the weights of the edges:
    `semiring(AT @ (share * x))`. `share` has no entry for a node that sends nothing. `AT`, the
    transpose, is kept on `G`: SuiteSparse multiplies by it many times faster than by `A`.
    """
    check_real(G._A, "The edge weights")
    AT = G.get_property("AT")
    if G.get_property("iso_value"):
        # Equal weights cancel, so an edge carries 1 / out-degree and no value is read.
        return AT, (1.0 / G.get_property("row_degrees+")).new(name="share"), plus_second[float]
    sums = G._cacheit("out_weight_sums", nonzero_out_weight_sums, G._A)
    return AT, (1.0 / sums).new(name="share"), plus_times[float]


def _distribution(v, name):
    """`v` scaled to sum to 1."""
    check_real(v, name)
    total = v.reduce(monoid.plus[float]).get(0)  # in floats, as there may be bools or int8s
    if total == 0:
        raise ZeroDivisionError(f"{name} sums to 0")
    return (v / total).new(name=name)


def pagerank(
    G, alpha=0.85, personalization=None, max_iter=100, tol=1e-6, nstart=None, dangling=None
):
    """The PageRank of each node: the share of its time a random surfer spends there.

    At each step the surfer follows an out-edge of the current node with probability `alpha`,
    chosen in proportion to the edge weights, and otherwise jumps to a node drawn from
    `personalization`. A dangling node, one whose out-weights sum to 0, has no edge to follow:
    there the surfer jumps instead, to a node drawn from `dangling`.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        A Matrix is read as a directed graph, `G[i, j]` the weight of the edge i -> j. Wrap it in
        a DiGraph to call this more than once: the graph keeps the transpose.
    alpha : float
        The chance of following an edge, from 0 up to but not including 1.
    personalization, dangling : Vector, optional
        Weights of the nodes to jump to, in row order; `G.dict_to_vector` makes one from a dict by
        label. They need not sum to 1, and a missing entry is 0. `personalization` is every node
        alike by default, and `dangling` is `personalization`.
    max_iter : int
    tol : float or None
        Stop when a step changes the ranks by less than this in total, the sum over all nodes of
        the absolute change. The result is then within `tol * alpha / (1 - alpha)` of the exact
        ranks, on a graph of any size. None takes exactly `max_iter` steps.
    nstart : Vector, optional
        Where to start, such as the ranks from before a small change to the graph. By default
        every node alike.

    Returns
    -------
    Vector
        A float for every node. They sum to 1.

    Raises
    ------
    ConvergenceFailure
        If `max_iter` steps were not enough. Step `k` changes the ranks by at most
        `2 * alpha**(k - 1)`, so the defaults always are.
    ZeroDivisionError
        If the weights in `personalization`, `dangling` or `nstart` sum to 0.
    """
    G = as_graph(G)
    n = len(G)
    x = Vector(float, n, name="pagerank")
    if n == 0:
        return x
    if nstart is None:
        x[:] = 1.0 / n
    else:
        x[:] = 0.0
        x(binary.plus) << _distribution(nstart, "nstart")
    p = 1.0 / n if personalization is None else _distribution(personalization, "personalization")
    if dangling is not None:
        dangling = _distribution(dangling, "dangling")

    AT, share, semiring = _flow(G)
    share *= alpha
    xprev = Vector(float, n, name="pagerank")
    sent = Vector(float, n, name="sent")
    change = None
    for _ in range(max_iter):
        x, xprev = xprev, x
        sent << share * xprev
        x[:] = 0.0
        x(binary.plus) << semiring(AT @ sent)
        # The ranks summed to 1, so what is missing now did not follow an edge: it jumps.
        jump = 1.0 - x.reduce().get(0)
        if dangling is None:
            x(binary.plus) << jump * p
        else:
            x(binary.plus) << (1.0 - alpha) * p
            x(binary.plus) << (jump - (1.0 - alpha)) * dangling
        if tol is not None:
            xprev << binary.minus(xprev | x)
            xprev << unary.abs(xprev)
            change = xprev.reduce().get(0)
            if change < tol:
                return x
    if tol is None:
        return x
    raise ConvergenceFailure(max_iter, change, x)


def personalized_pagerank(G, seeds, alpha=0.85, max_iter=100, tol=1e-6):
    """The PageRank around each of many seeds, computed together.

    Row `i` of the result is `pagerank` with every jump, a dangling node's too, going back to
    `seeds[i]`: a measure of how near each node is to that seed.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        As for `pagerank`.
    seeds : list of nodes, or Matrix
        A Matrix has a row for each set of seeds and a column for each node of `G`. Its values
        weigh the seeds in a row; they must not be negative, and need not sum to 1.
    alpha : float
        The chance of following an edge: the larger, the further from the seed the ranks spread.
    max_iter : int
    tol : float or None
        As for `pagerank`, for every row. All rows take the steps the slowest one needs.

    Returns
    -------
    Matrix
        A float for every node, in a row for each seed. Each row sums to 1. Two matrices of this
        size are held at once, 16 bytes for every seed and node, so pass many seeds in parts.

    Raises
    ------
    ConvergenceFailure
        If `max_iter` steps were not enough for every row.
    ZeroDivisionError
        If a row of a `seeds` Matrix sums to 0.
    """
    if output_type(seeds) is Vector:
        raise TypeError(
            "seeds must be a list of nodes or a Matrix with a row for each set of seeds. "
            "For one set, pass the Vector to `pagerank` as `personalization`"
        )
    if isinstance(seeds, TransposedMatrix):
        seeds = seeds.new()
    G = as_graph(G)
    n = len(G)
    # A row for each node while it runs, so that the ranks an edge moves lie side by side. With a
    # row for each seed this takes no less time than one seed after another.
    if output_type(seeds) is Matrix:
        check_real(seeds, "seeds")
        if seeds.reduce_scalar(monoid.min).get(0) < 0:
            raise ValueError("seeds must not be negative")
        sums = seeds.reduce_rowwise(monoid.plus[float]).new().select("!=", 0).new()
        if sums.nvals < seeds.nrows:
            raise ZeroDivisionError("a row of seeds sums to 0")
        P = plus_times[float](seeds.T @ (1.0 / sums).new().diag()).new(name="seeds")
    else:
        ids = G.list_to_ids(seeds)
        P = Matrix.from_coo(ids, np.arange(len(ids)), 1.0, nrows=n, ncols=len(ids), name="seeds")
    if 0 in P.shape:
        return Matrix(float, P.ncols, n, name="personalized_pagerank")
    X = Matrix(float, n, P.ncols)
    X[:, :] = 0.0
    X(binary.plus) << P

    AT, share, semiring = _flow(G)
    flow = semiring(AT @ (alpha * share).new().diag()).new(name="flow")
    Xprev = Matrix(float, n, P.ncols)
    change = None
    for _ in range(max_iter):
        X, Xprev = Xprev, X
        X[:, :] = 0.0
        X(binary.plus) << plus_times(flow @ Xprev)
        jump = (1.0 - X.reduce_columnwise()).new()
        X(binary.plus) << plus_times(P @ jump.diag())
        if tol is not None:
            Xprev << binary.minus(Xprev | X)
            Xprev << unary.abs(Xprev)
            change = Xprev.reduce_columnwise().new().reduce(monoid.max).get(0)
            if change < tol:
                break
    del Xprev  # room for the transpose
    X = X.T.new(name="personalized_pagerank")
    if tol is None or (change is not None and change < tol):
        return X
    raise ConvergenceFailure(max_iter, change, X)


def google_matrix(
    G: Graph,
    alpha=0.85,
    personalization=None,
    nodelist=None,
    dangling=None,
    name="google_matrix",
) -> Matrix:
    """The chance that PageRank's random walk goes from each node to each other in one step.

    With probability `alpha` the walk follows an outgoing edge, each as likely as its weight says,
    and otherwise it starts again at a random node. The result is a float Matrix whose rows add up
    to 1, and a missing entry is 0. It has all `n**2` entries unless `personalization` is given.
    `pagerank` finds its answer without it.

    Parameters
    ----------
    personalization : Vector, optional
        How likely each node is as a place to start again. A missing entry is 0. By default all
        nodes are as likely.
    nodelist : list, optional
        The labels of the nodes to take, in the order of the rows. By default it is all of them.
        Edges to other nodes then do not count.
    dangling : Vector, optional
        How likely each node is to come next where the walk would follow an edge and there is none.
        By default this is as for starting again.

    Raises
    ------
    ZeroDivisionError
        If the values of `personalization` add up to 0.
    """
    A = G._A
    ids = G.list_to_ids(nodelist)
    if ids is not None:
        A = A[ids, ids].new(float, name=name)
    else:
        A = A.dup(float, name=name)
    N = A.nrows
    if N == 0:
        return A

    # Personalization vector or scalar
    if personalization is None:
        p = 1.0 / N
    else:
        if ids is not None:
            personalization = personalization[ids].new(name="personalization")
        denom = personalization.reduce().get(0)
        if denom == 0:
            raise ZeroDivisionError("personalization sums to 0")
        p = (personalization / denom).new(mask=personalization.V, name="p")

    row_sums = nonzero_out_weight_sums(A)
    is_dangling = row_sums.nvals < N
    if is_dangling:
        empty_rows = (~row_sums.S).new(name="empty_rows")
        # A row whose weights sum to zero has entries; the dangling row replaces all of them.
        A << binary.second(row_sums & A)
        if dangling is not None:
            if ids is not None:
                dangling = dangling[ids].new(name="dangling")
            dangling_weights = (1.0 / dangling.reduce().get(0) * dangling).new(
                mask=dangling.V, name="dangling_weights"
            )
            A << binary.first(empty_rows.outer(dangling_weights) | A)
        elif personalization is None:
            A << binary.first((p * empty_rows) | A)
        else:
            A << binary.first(empty_rows.outer(p) | A)

    scale = A.reduce_rowwise(monoid.plus).new(float)
    scale << alpha / scale
    A << scale * A
    p *= 1 - alpha
    if personalization is None:
        # Add a scalar everywhere, which makes A dense
        A(binary.plus)[:, :] = p
    else:
        A << A + p
    return A
