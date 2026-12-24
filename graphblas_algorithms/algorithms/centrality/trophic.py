import numpy as np
from graphblas import Vector, binary, monoid, select, unary
from graphblas.semiring import any_first, any_second, any_times

from ...classes.digraph import DiGraph
from .._bfs import walk
from .._helpers import as_directed_graph, check_real, no_negative_weights
from .._linear import solve
from ..exceptions import EmptyGraphError, GraphBlasAlgorithmException, NoPath

__all__ = ["trophic_differences", "trophic_incoherence_parameter", "trophic_levels"]

_TOO_HIGH = (
    "Some levels are above 1e12, so high that rounding leaves fewer than three digits. It takes "
    "nodes that eat almost only each other, or a long chain of nodes that also eat what is "
    "further up"
)


@no_negative_weights
def trophic_levels(G, *, weighted=True):
    """How far up the food chain each node is, where edges lead from the eaten to the eater.

    A node without incoming edges, such as a plant, has level 1. Any other is one above the mean
    level of what it eats, by the weights of its incoming edges. The same goes for whatever is made
    of other things, or gets its information from others.

    Parameters
    ----------
    G : DiGraph or Matrix
        A Matrix is read as a directed graph, `G[i, j]` the weight of the edge i -> j.
    weighted : bool
        `weighted=False` leaves out the weights, so each edge counts as 1. The weights must be
        finite and not negative. Only their shares of the sum at a node matter. An edge of weight 0
        counts as none.

    Returns
    -------
    Vector
        A float for every node, at least 1.

    Raises
    ------
    NoPath
        If no path leads to some node from one without incoming edges, as in a cycle of nodes that
        eat only each other. Their levels would have no end.
    ValueError
        If some levels are above some 4e12, where rounding leaves fewer than three digits. It takes
        nodes that eat almost only each other, or a long chain of nodes that also eat what is
        further up.

    Examples
    --------
    An owl eats voles, which eat grass. Of what a fox eats, a quarter is berries and the rest voles:

    >>> import graphblas_algorithms as ga
    >>> eaten = ["grass", "vole", "berry", "vole"]
    >>> eater = ["vole", "owl", "fox", "fox"]
    >>> web = ga.DiGraph.from_edges(eaten, eater, [1, 1, 1, 3])
    >>> web.vector_to_dict(ga.trophic_levels(web))
    {'grass': 1.0, 'vole': 2.0, 'owl': 3.0, 'berry': 1.0, 'fox': 2.75}
    """
    G = as_directed_graph(G, weighted=weighted)
    shares = _shares(G)
    starts = _without_entry(shares.reduce_rowwise(monoid.any).new())
    reached, _parent = walk(DiGraph(shares), starts, direction="in")
    if len(missing := _without_entry(reached)) > 0:
        (name,) = G.list_to_keys(missing[:1])
        raise NoPath(
            f"No path leads to {len(missing)} of the nodes, such as {name!r}, from a node without "
            "incoming edges, where the levels start. Leave them out, or add what they live on"
        )
    try:
        levels = solve(shares, np.ones(len(G)))
    except np.linalg.LinAlgError:  # which is a ValueError
        raise np.linalg.LinAlgError(_TOO_HIGH) from None
    if levels is None:
        raise GraphBlasAlgorithmException(
            "The paths are too long and there are too many: this would take too much memory"
        )
    # What the rounding of a share does to the levels grows with the greatest of them
    if not np.abs(levels).max(initial=0) * np.finfo(float).eps <= 1e-3:  # or if it is NaN
        raise ValueError(_TOO_HIGH)
    return Vector.from_dense(levels, name="trophic_levels")


def _without_entry(v):
    """The ids where `v` has none."""
    return np.setdiff1d(np.arange(v.size), v.to_coo(values=False)[0], assume_unique=True)


def _shares(G):
    """In row `v` and column `u`, the share of `u` in the sum of the weights that lead to `v`."""
    check_real(G._A, "The edge weights")
    A = select.valuene(G.get_property("AT"), 0).new(float)
    if not unary.isfinite(A).reduce_scalar(monoid.land).get(True):
        raise ValueError("The weights must be finite")
    greatest = unary.abs(A).new().reduce_scalar(monoid.max).get(0) or 1.0
    A << A / greatest  # so that no sum is infinite
    total = A.reduce_rowwise(monoid.plus).new()
    # The sum may be 0 if some are negative. As in NetworkX, the node's level is 1 then.
    total << select.valuene(total, 0)
    return any_times(unary.minv(total).new().diag() @ A).new()


@no_negative_weights
def trophic_differences(G, *, weighted=True):
    """How many levels each edge goes up: the `trophic_levels` of its end less that of its start.

    Parameters
    ----------
    G : DiGraph or Matrix
        A Matrix is read as a directed graph, `G[i, j]` the weight of the edge i -> j.
    weighted : bool
        `weighted=False` leaves out the weights, so each edge counts as 1. They only matter for the
        levels, as in `trophic_levels`.

    Returns
    -------
    Matrix
        A float for every edge. It is below 0 if the edge leads down. The mean of those that lead to
        a node, by their weights, is 1.

    Raises
    ------
    NoPath, ValueError
        As `trophic_levels` does.
    """
    G = as_directed_graph(G, weighted=weighted)
    levels = trophic_levels.unchecked(G, weighted=True).diag()
    ends = any_second(G._A @ levels).new()
    starts = any_first(levels @ G._A).new()
    return binary.minus(ends & starts).new(name="trophic_differences")


@no_negative_weights
def trophic_incoherence_parameter(G, *, weighted=True, cannibalism=False):
    """How far a food web is from one with whole levels, each living on the one below.

    It is the standard deviation of `trophic_differences`: 0 if each edge goes up by one level, and
    larger the more nodes live on several levels.

    Parameters
    ----------
    G : DiGraph or Matrix
        A Matrix is read as a directed graph, `G[i, j]` the weight of the edge i -> j.
    weighted : bool
        `weighted=False` leaves out the weights, so each edge counts as 1. They only matter for the
        levels, as in `trophic_levels`: in the deviation, all edges count the same.
    cannibalism : bool
        Whether to count self-loops. By default they are left out from the start.

    Returns
    -------
    float

    Raises
    ------
    EmptyGraphError
        If there is no edge to count.
    NoPath, ValueError
        As `trophic_levels` does.
    """
    G = as_directed_graph(G, weighted=weighted)
    if not cannibalism:
        G = G.subgraph_of(G.get_property("offdiag"))
    differences = trophic_differences.unchecked(G, weighted=True)
    if differences.nvals == 0:
        raise EmptyGraphError("There is no edge, and so no difference between levels")
    return float(np.std(differences.to_coo(rows=False, columns=False)[2]))
