import numpy as np
from graphblas import Matrix, Vector, binary, monoid, select, unary
from graphblas.core.matrix import TransposedMatrix
from graphblas.core.utils import output_type
from graphblas.semiring import (
    any_second,
    any_times,
    any_truediv,
    plus_first,
    plus_second,
    plus_times,
)

from .._helpers import (
    as_graph,
    check_argument,
    check_not_option,
    check_real,
    failure,
    is_answer,
    new_sparse,
)

__all__ = [
    "approximate_personalized_pagerank",
    "google_matrix",
    "pagerank",
    "personalized_pagerank",
]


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


def _distribution(G, v, name):
    """`v` scaled to sum to 1."""
    check_argument(G, v, name)
    check_real(v, name)
    total = v.reduce(monoid.plus[float]).get(0)  # in floats, as there may be bools or int8s
    if total == 0:
        raise ZeroDivisionError(f"{name} sums to 0")
    return (v / total).new(name=name)


def pagerank(
    G, alpha=0.85, personalization=None, *, max_iter=100, tol=1e-6, nstart=None, dangling=None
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
        label. They need not sum to 1, and a missing entry is 0. A greater value means more jumps
        there, so do not give a distance; to jump to some nodes, give `G.list_to_vector(nodes)`.
        `personalization` is every node alike by default, and `dangling` is `personalization`.
    max_iter : int
    tol : float or None
        Stop when the absolute changes of all nodes in a step add up to less than this share of the
        sum of the values, which is 1. The result is then within `tol * alpha / (1 - alpha)` of the
        exact ranks, on a graph of any size. None takes exactly `max_iter` steps.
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

    Examples
    --------
    An edge gives rank to the node it points to. To see who has the most, look at the ranks by name:

    >>> import graphblas_algorithms as ga
    >>> source, target = ["ann", "bob", "cat", "dan", "dan"], ["cat", "cat", "dan", "cat", "ann"]
    >>> links = ga.DiGraph.from_edges(source, target)
    >>> ranks = links.vector_to_dict(ga.pagerank(links))
    >>> sorted(ranks, key=ranks.get, reverse=True)
    ['cat', 'dan', 'ann', 'bob']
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
        x(binary.plus) << _distribution(G, nstart, "nstart")
    p = 1.0 / n if personalization is None else _distribution(G, personalization, "personalization")
    if dangling is not None:
        dangling = _distribution(G, dangling, "dangling")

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
            if not change >= tol:  # or it is NaN
                break
    if is_answer(x, change, tol):
        return x
    raise failure(G, max_iter, change, x, needs_positive=True)


def _seed_columns(G, seeds):
    """A column for each seed, or each row of a `seeds` Matrix, that sums to 1."""
    if output_type(seeds) is Vector:
        raise TypeError(
            "seeds must be a list of nodes or a Matrix with a row for each set of seeds. "
            "For one set, pass the Vector to `pagerank` as `personalization`"
        )
    if isinstance(seeds, TransposedMatrix):
        seeds = seeds.new()
    if output_type(seeds) is Matrix:
        check_real(seeds, "seeds")
        if seeds.nvals and seeds.reduce_scalar(monoid.min).new().get(0) < 0:
            raise ValueError("The weights of the seeds must not be negative")
        sums = seeds.reduce_rowwise(monoid.plus[float]).new().select("!=", 0).new()
        if sums.nvals < seeds.nrows:
            raise ZeroDivisionError("a row of seeds sums to 0")
        scale = (1.0 / sums).new()
        _, factors = scale.to_coo(indices=False)
        if not ((factors > 0) & (factors < np.inf)).all():  # NaN fails both
            raise ValueError("Each row of seeds must have a finite sum, not below 1e-308")
        return plus_times[float](seeds.T @ scale.diag()).new(name="seeds")
    ids = G.list_to_ids(seeds)
    return Matrix.from_coo(
        ids, np.arange(len(ids)), 1.0, nrows=len(G), ncols=len(ids), name="seeds"
    )


def personalized_pagerank(G, seeds, alpha=0.85, *, max_iter=100, tol=1e-6):
    """The PageRank around each of many seeds, computed together.

    Row `i` of the result is `pagerank` with every jump, a dangling node's too, going back to
    `seeds[i]`: a measure of how near each node is to that seed. If the nodes nearest to each seed
    are enough, `approximate_personalized_pagerank` finds most of them sooner.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        As for `pagerank`.
    seeds : list of labels, or Matrix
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
        A float for every node, in a row for each seed. Each row sums to 1. Three matrices of
        this size are in use at once, 24 bytes for every seed and node, so pass many seeds in parts.

    Raises
    ------
    ConvergenceFailure
        If `max_iter` steps were not enough for every row.
    ZeroDivisionError
        If a row of a `seeds` Matrix sums to 0.

    Examples
    --------
    The three nodes nearest to Ann, who is one of them. Row 0 is Ann's, the first of the seeds:

    >>> import graphblas_algorithms as ga
    >>> one = ["ann", "ann", "bob", "cat", "dan", "dan", "eve"]
    >>> other = ["bob", "cat", "cat", "dan", "eve", "fay", "fay"]
    >>> friends = ga.Graph.from_edges(one, other)
    >>> ranks = ga.personalized_pagerank(friends, ["ann", "fay"])
    >>> near_ann = friends.vector_to_dict(ranks[0, :])
    >>> sorted(near_ann, key=near_ann.get, reverse=True)[:3]
    ['ann', 'cat', 'bob']
    """
    G = as_graph(G)
    n = len(G)
    # A row for each node while it runs, so that the ranks an edge moves lie side by side. With a
    # row for each seed this takes no less time than one seed after another.
    P = _seed_columns(G, seeds)
    if 0 in P.shape:
        return Matrix(float, P.ncols, n, name="personalized_pagerank")
    X = Matrix(float, n, P.ncols)
    X[:, :] = 0.0
    X(binary.plus) << P

    AT, share, semiring = _flow(G)
    flow = new_sparse(semiring(AT @ (alpha * share).new().diag()), name="flow")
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
            if not change >= tol:  # or it is NaN
                break
    del Xprev  # room for the transpose
    X = X.T.new(name="personalized_pagerank")
    if is_answer(X, change, tol):
        return X
    raise failure(G, max_iter, change, X, needs_positive=True)


def _push_flow(G):
    """What `approximate_personalized_pagerank` reads of a graph, kept on it for the next call.

    `(share, unit, ends)`: a diagonal of one over each node's sum of out-weights, the mean weight,
    and the nodes that send nothing, or None. `share` counts those as having one mean edge.
    """
    if G.get_property("iso_value"):
        sums, unit = G.get_property("row_degrees+").dup(float), 1.0
    else:
        sums = G._cacheit("out_weight_sums", nonzero_out_weight_sums, G._A)
        unit = sums.reduce().get(0) / G._A.nvals if sums.nvals else 1.0
    ends = None
    if sums.nvals < sums.size:
        ends = Vector(bool, sums.size, name="ends")
        ends(~sums.S)[:] = True
        sums = sums.dup()
        sums(ends.S)[:] = unit
    share = (1.0 / sums).new()
    if not np.isfinite(unit) or not np.isfinite(share.reduce(monoid.max).get(0)):
        raise ValueError(
            "The weights and their sum must be finite, and those of a node must sum to 0 or to "
            "more than 1e-308"
        )
    return share.diag(name="share"), unit, ends


def _rows(A, which):
    """`A` with only the rows that `which` has an entry for."""
    return any_second[A.dtype](which.diag() @ A).new(name=A.name)


def approximate_personalized_pagerank(G, seeds, epsilon=1e-6, *, alpha=0.85):
    """The nodes near each of many seeds in a large graph, ranked by an approximate PageRank.

    `personalized_pagerank` without the nodes that would get next to nothing. The time and memory
    for a seed depend on `epsilon` and little on the size of the graph. In tests on
    graphs of 0.3 to 69 million edges, it was 1 to 25 times faster, the most on the largest graph,
    and found 88 to 100% of the ten nodes nearest to a seed, on average. Where it found the least,
    `epsilon=1e-7` found 99%, in about twice the time. `epsilon=1e-5` was 5 to 85 times faster than
    `personalized_pagerank`, and found 60 to 100%.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        As for `pagerank`, with no weight that is negative or not finite.
    seeds : list of labels, or Matrix
        As for `personalized_pagerank`.
    epsilon : float
        A node passes its rank on until less than `epsilon` for each of its out-edges is left. A
        tenth of it reaches further, in up to ten times the time and memory.
    alpha : float
        The chance of following an edge, at least 0 and less than 1. Near 1 the search takes very
        long: the time grows as `1 / (epsilon * (1 - alpha))`, even on a graph of one node.

    Returns
    -------
    Matrix
        A row for each seed and a column for each node. No entry is above its exact value, and a
        missing one is a node that was not reached. About 40 bytes for each entry are in
        use while it is computed, so pass many seeds in parts: on a social network of 69 million
        edges a seed had 70,000 entries, so a thousand need about 3 GB.

    Notes
    -----
    What the sum of a row lacks of 1 is the total error of the row. On a social network that can
    be a third, though most of the nodes nearest to the seed are found.

    On an undirected graph where every seed has an edge, each entry is short by less than
    `epsilon` times the degree of its node. On a directed graph no such bound holds: a node that
    many others point to can be short by far more, and only the sum of the row tells.

    The degree is the number of out-edges or, in a weighted graph, the sum of their weights over
    the mean weight of the graph, so that the scale of the weights does not matter.

    For one seed, the degrees of the nodes that pass their rank on, each counted every time it
    does, sum to at most `1 / (epsilon * (1 - alpha))`. That bounds the work, whatever the graph.

    References
    ----------
    R. Andersen, F. Chung and K. Lang, "Local Graph Partitioning using PageRank Vectors", 2006.
    """
    if not epsilon > 0:
        raise ValueError(f"epsilon must be greater than 0; got {epsilon}")
    if not 0 <= alpha < 1:
        raise ValueError(f"alpha must be at least 0 and less than 1; got {alpha}")
    G = as_graph(G)
    _check_push_weights(G)
    P = _seed_columns(G, seeds).T.new(name="seeds")
    k, n = P.shape
    if k == 0 or n == 0:
        return Matrix(float, k, n, name="approximate_personalized_pagerank")
    done = _push(G, P, epsilon, alpha)
    share = G._cacheit("push_flow", _push_flow, G)[0]
    return any_truediv[float](((1 - alpha) * done).new() @ share).new(
        name="approximate_personalized_pagerank"
    )


def _check_push_weights(G):
    check_real(G._A, "The edge weights")
    if G.get_property("has_negative_edges+"):
        raise ValueError("The weights must not be negative")


def _push(G, P, epsilon, alpha, start=None):
    """The ranks of `approximate_personalized_pagerank` over `1 - alpha` and a node's out-weights.

    `P` has a row for each set of seeds, which sums to 1, and is overwritten. `start` is a Vector of
    the rank that each row has to give away, instead of 1. More reaches further, as a smaller
    `epsilon` does.
    """
    k, n = P.shape
    share, unit, ends = G._cacheit("push_flow", _push_flow, G)
    semiring = plus_first[float] if G.get_property("iso_value") else plus_times[float]
    threshold = epsilon / unit
    if threshold < np.finfo(float).tiny:
        # Rounding would keep what is left from ever falling below it
        raise ValueError(f"epsilon={epsilon} is too small for weights of about {unit}")

    # Ranks are held over the node's sum of out-weights, so that one threshold serves all nodes
    # and an edge carries its weight times what its node holds.
    P << any_times(P @ share)
    left = P.dup(name="left") if start is None else any_times(start.diag() @ P).new(name="left")
    done = Matrix(float, k, n)
    active = k
    A = G.get_property("A")
    while True:
        front = select.valuege(left, threshold).new(name="front")
        if front.nvals == 0:
            break
        busy = front.reduce_rowwise(monoid.any).new(name="busy")
        if 2 * busy.nvals < active:
            # Most seeds finish early; without their rows the later steps are cheap.
            idle = Vector(bool, k)
            idle(~busy.S)[:] = True
            done(binary.plus) << _rows(left, idle)
            left = _rows(left, busy)
            active = busy.nvals
        done(binary.plus) << front
        left << select.valuelt(left, threshold)
        front << alpha * front
        left(binary.plus) << any_times(semiring(front @ A).new() @ share)
        if ends is not None:
            back = plus_first[float](front @ ends).new()
            back << unit * back
            left(binary.plus) << any_times(back.diag() @ P)
    done(binary.plus) << left
    return done


def google_matrix(G, nodes=None, *, alpha=0.85, personalization=None, dangling=None):
    """The chance that PageRank's random walk goes from each node to each other in one step.

    With probability `alpha` the walk follows an outgoing edge, each as likely as its weight says,
    and otherwise it starts again at a random node. The result is a float Matrix whose rows add up
    to 1, and a missing entry is 0. It has all `n**2` entries unless `personalization` is given, so
    it is for small graphs, or for few `nodes`. `pagerank` finds its answer without it.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
    nodes : list of labels or Vector, optional
        The nodes to take, in the order of the rows; those of a Vector are in row order. Edges to
        other nodes are left out. By default it is all nodes, in row order.
    alpha : float
    personalization : Vector, optional
        How likely each node of `G` is as a place to start again, in row order, also with `nodes`.
        A missing entry is 0. By default all nodes are as likely.
    dangling : Vector, optional
        How likely each node is to come next where the walk would follow an edge and there is none,
        in the same order. By default this is as for starting again.

    Raises
    ------
    ZeroDivisionError
        If the values of `personalization` add up to 0, or those of `dangling` where it is used.
    """
    G = as_graph(G)
    check_real(G._A, "The edge weights")
    check_not_option(nodes, "alpha")
    ids = G.list_to_ids(nodes)
    if ids is not None:
        A = G._A[ids, ids].new(float, name="google_matrix")
    else:
        A = G._A.dup(float, name="google_matrix")
    N = A.nrows
    if N == 0:
        return A

    if dangling is not None:
        check_argument(G, dangling, "dangling")

    # Personalization vector or scalar
    if personalization is None:
        p = 1.0 / N
    else:
        check_argument(G, personalization, "personalization")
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
