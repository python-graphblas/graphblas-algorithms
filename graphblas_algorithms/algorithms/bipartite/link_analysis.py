import numpy as np
from graphblas import Vector, binary, monoid, unary
from graphblas.semiring import plus_times

from .._helpers import as_graph, check_argument, check_real, new_sparse, no_negative_weights
from .._iteration import failure, is_answer, normalize, step_change

__all__ = ["birank"]


class ChangePerNode(float):
    """A `tol` for the mean change of a side, that of a value above 1 being a share of it.

    It is how NetworkX's `birank` compares two steps.
    """


@no_negative_weights
def birank(
    G,
    nodes,
    *,
    alpha=None,
    beta=None,
    personalization=None,
    weighted=True,
    max_iter=1000,
    tol=1e-6,
):
    """The BiRank of each node of a bipartite graph: the two sides rank each other.

    A product ranks high if buyers who rank high bought it, and a buyer ranks high for buying such
    products. An edge between a node of degree `a` and one of degree `b` counts as its weight over
    the square root of `a * b`, so that buying everything, or being bought by everyone, helps less;
    a degree here is the sum of the weights of a node's edges.

    What makes the ranks tell more than the degrees is `personalization`, what is known beforehand.
    With the products that someone has bought, the ranks of the others say what to recommend.
    Without it, and with the default `alpha` and `beta`, the ranks in a connected graph are in
    proportion to the square roots of the degrees.

    Parameters
    ----------
    G : Graph
        The direction of edges does not matter; if they go both ways between two nodes, their
        weights add up. Buyer 1 and product 1 need different labels, such as `("buyer", 1)` and
        `("product", 1)`, or they are one node.
    nodes : list of labels or Vector
        One side of the graph. Only the edges between these nodes and the others count, so `G` need
        not be bipartite.
    alpha, beta : float, optional
        From 0 to 1: how much of the rank of each of `nodes`, and of each of the others, comes from
        its neighbors. The rest comes from `personalization`. By default it is 0.8 on a side that
        has a value there, and 1 on one that has none.
    personalization : Vector, optional
        What each node of `G`, on either side, has to begin with, in row order;
        `G.dict_to_vector` makes one from a dict by label. A missing entry is 0. The ranks grow in
        proportion to it.
    weighted : bool
        `weighted=False` leaves out the weights, so each edge counts as 1.
    max_iter : int
    tol : float or None
        Stop when, on each side, the absolute changes of all nodes in a step add up to less than
        this share of the sum of the values. None takes exactly `max_iter` steps.

    Returns
    -------
    Vector
        A float for every node. If `alpha` and `beta` are both 1, those of each side sum to 1.

    Raises
    ------
    ConvergenceFailure
        If `max_iter` steps were not enough. Its `result` has the ranks so far.
    ValueError
        If a weight or a value of `personalization` is negative, or a side has no node.

    Examples
    --------
    What should be recommended to Ann, who has bought tea?

    >>> import graphblas_algorithms as ga
    >>> buyers = ["ann", "bob", "bob", "cat", "cat", "dan"]
    >>> products = ["tea", "tea", "cup", "cup", "pan", "pan"]
    >>> G = ga.Graph.from_edges(buyers, products)
    >>> bought = G.dict_to_vector({"tea": 1})
    >>> ranks = ga.bipartite.birank(G, ["tea", "cup", "pan"], personalization=bought)
    >>> ranks = G.vector_to_dict(ranks)
    >>> max(["cup", "pan"], key=ranks.get)
    'cup'

    References
    ----------
    X. He, M. Gao, M.-Y. Kan and D. Wang, "BiRank: Towards Ranking on Bipartite Graphs", 2017.
    """
    G = as_graph(G, weighted=weighted)
    check_real(G._A, "The edge weights")
    n = len(G)
    is_top = np.zeros(n, bool)
    is_top[G.list_to_ids(nodes)] = True
    sides = [np.flatnonzero(is_top), np.flatnonzero(~is_top)]
    if not all(side.size for side in sides):
        raise ValueError("Each side of the graph needs a node: `nodes` has all of them, or none")
    if personalization is None:
        personalization = Vector(float, n)
    check_argument(G, personalization, "personalization")
    check_real(personalization, "personalization")
    if personalization.reduce(monoid.min).new(float).get(0) < 0:
        raise ValueError("The values of personalization must not be negative")

    kept, given = [], []
    for name, share, side in zip(["alpha", "beta"], [alpha, beta], sides, strict=True):
        own = personalization[side].new(float)
        if share is None:
            share = 0.8 if own.reduce().get(0) else 1.0
        if not 0 <= share <= 1:
            raise ValueError(f"{name} must be from 0 to 1; got {share}")
        kept.append(float(share))
        given.append(((1 - share) * own).new())

    top, bottom = sides
    W = new_sparse(G._A[bottom, top], float)
    if G.is_directed():
        W(binary.plus) << G._A[top, bottom].new().T
    from_top = plus_times(_over_root(W.reduce_rowwise()) @ W).new()
    from_top << plus_times(from_top @ _over_root(W.reduce_columnwise()))
    from_bottom = (kept[0] * from_top.T).new()
    from_top *= kept[1]

    def step(x, S, neighbors, given):
        x[:] = 0.0
        x(binary.plus) << plus_times(S @ neighbors)
        x(binary.plus) << given

    p, p_prev = Vector(float, top.size), Vector(float, top.size)
    u, u_prev = Vector(float, bottom.size), Vector(float, bottom.size)
    # Unless both shares are 1, every start leads to the same ranks. From 0, those that nothing
    # given reaches are 0 at once. Else they shrink forever, by the same share in each step.
    # NetworkX starts at 1 / n, and for its `tol` the steps are to be the same as there.
    from_zero = kept != [1, 1] and not isinstance(tol, ChangePerNode)
    p[:] = 0.0 if from_zero else 1.0 / top.size
    step(u, from_top, p, given[1])
    change = None
    for _ in range(max_iter):
        p, p_prev, u, u_prev = p_prev, p, u_prev, u
        step(p, from_bottom, u_prev, given[0])
        step(u, from_top, p, given[1])
        if tol is not None:
            changes = [_change(p_prev, p, tol), _change(u_prev, u, tol)]
            change = float(np.max(changes))  # NaN if one of them is
            if not change >= tol:
                break
    if kept == [1, 1]:  # only the sum of what each piece of the graph began with decides the scale
        normalize(p, "L1")
        normalize(u, "L1")
    x = Vector(float, n, name="birank")
    x[top] << p
    x[bottom] << u
    if is_answer(x, change, tol):
        return x
    raise failure(G, max_iter, change, x)


def _over_root(degrees):
    """A diagonal Matrix to divide by the square root of each degree, but for a 0."""
    degrees = degrees.new(float)
    degrees((degrees == 0).new().V) << 1.0
    return (1.0 / unary.sqrt(degrees).new()).new().diag()


def _change(xprev, x, tol):
    """What the last step changed on one side, to compare with `tol`. This modifies `xprev`."""
    if not isinstance(tol, ChangePerNode):
        return step_change(xprev, x, tol)
    size = binary.max(xprev, 1.0).new()
    xprev << binary.minus(xprev | x)
    xprev << unary.abs(xprev)
    xprev << binary.truediv(xprev & size)
    return xprev.reduce().get(0) / x.size
