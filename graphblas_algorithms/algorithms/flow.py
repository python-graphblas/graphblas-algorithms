from typing import NamedTuple

import numpy as np
import scipy as sp
from graphblas import Matrix, Vector

from ._helpers import as_graph, check_real
from .exceptions import Unbounded

__all__ = ["maximum_flow", "minimum_cut"]


class MaximumFlow(NamedTuple):
    value: int
    flow: Matrix


class MinimumCut(NamedTuple):
    value: int
    source_side: Vector


def maximum_flow(G, source, target):
    """The most that can flow from `source` to `target`, and how much of it each edge carries.

    What flows into a node flows out again, except at `source` and `target`. SciPy finds the flow,
    with Dinic's algorithm.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        A weight is the capacity of its edge: an integer, or inf for no limit. An edge of an
        undirected graph can carry that much in either direction. Without weights each edge
        carries 1. An edge whose weight is negative or NaN carries nothing. To read a NetworkX
        graph, call `ga.DiGraph.from_networkx(G, weight="capacity", default=np.inf)`, as there an
        edge without a capacity has no limit.
    source, target : label

    Returns
    -------
    value : int
    flow : Matrix
        The flow along each edge that has some, by row number. Of two edges in opposite directions,
        only one has a flow. Other flows can have the same `value`.

    Raises
    ------
    Unbounded
        If a path of edges without a limit goes from `source` to `target`.
    NotImplementedError
        If a capacity is a fraction, or too large for SciPy's 32-bit integers. The message says how
        to scale them.

    Notes
    -----
    The time depends on how much flows how far, more than on the size of the graph. Between two
    nodes of a graph with a million edges it was 0.1 seconds if the edges are random, and up to 0.8
    in a road-like grid. From one side of a grid to the other, 360,000 edges took 4.5 seconds. A
    path of 32,000 nodes that each have an edge to `target` took 11 seconds.

    Examples
    --------
    How many liters a second get from the spring to the town, and through which pipes? Rows with the
    same ends are one pipe, so for pipes side by side say `dup_op="plus"` to `from_edges`:

    >>> import graphblas_algorithms as ga
    >>> start = ["spring", "spring", "mill", "mill", "farm"]
    >>> end = ["mill", "farm", "farm", "town", "town"]
    >>> pipes = ga.DiGraph.from_edges(start, end, [9, 4, 3, 5, 9])
    >>> value, flow = ga.maximum_flow(pipes, "spring", "town")
    >>> value
    12
    >>> pipes.matrix_to_dicts(flow)
    {'spring': {'mill': 8, 'farm': 4}, 'mill': {'farm': 3, 'town': 5}, 'farm': {'town': 7}}
    """
    G = as_graph(G)
    value, unit, _, flow = _solve(G, *_end_ids(G, source, target))
    # Each flow is there twice: as it is, and as a negative one in the opposite direction.
    flow = flow.tocoo()
    is_along = flow.data > 0
    amounts = flow.data[is_along].astype(np.int64) * unit
    n = len(G)
    rows, cols = flow.row[is_along], flow.col[is_along]
    return MaximumFlow(value, Matrix.from_coo(rows, cols, amounts, nrows=n, ncols=n, name="flow"))


def minimum_cut(G, source, target):
    """The least capacity to take away so that nothing flows from `source` to `target`.

    `G`, `value` and the errors are as for `maximum_flow`.

    Returns
    -------
    value : int
    source_side : Vector
        True for each node on the side of `source`. The edges to cut are those from these nodes to
        the others, which `edge_boundary(G, source_side)` gives. Where several cuts are as small,
        this is the one that leaves the fewest nodes on the side of `target`.
    """
    G = as_graph(G)
    source_id, target_id = _end_ids(G, source, target)
    value, _, capacities, flow = _solve(G, source_id, target_id)
    left = (capacities - flow).T.tocsr()
    ids = np.flatnonzero(~_reached(left, target_id))
    return MinimumCut(value, Vector.from_coo(ids, True, size=len(G), name="source_side"))


def _end_ids(G, source, target):
    source_id, target_id = G.list_to_ids([source, target]).tolist()
    if source_id == target_id:
        raise ValueError(f"source and target are the same node: {source!r}")
    return source_id, target_id


def _reached(A, start):
    """Which nodes a walk from `start` reaches along the entries of the SciPy array `A` over 0."""
    A.data = np.where(A.data > 0, A.data, 0)
    A.eliminate_zeros()
    is_reached = np.zeros(A.shape[0], bool)
    order = sp.sparse.csgraph.breadth_first_order(A, start, return_predecessors=False)
    is_reached[order] = True
    return is_reached


def _solve(G, source, target):
    """`(value, unit, capacities, flow)`, the last two as SciPy arrays in multiples of `unit`."""
    check_real(G._A, "The capacities")
    capacities, limit = _capacities(G, source, target)
    capacities, unit = _in_32_bits(capacities, limit)
    value, flow = _scipy_flow(capacities, source, target, is_symmetric=not G.is_directed())
    return value * unit, unit, capacities, flow


def _scipy_flow(capacities, source, target, *, is_symmetric):
    """`(value, flow)`, each flow being there twice: also as a negative one, the opposite way."""
    # Dinic's algorithm searches from its source, and is much faster from the end that has less
    # capacity. The flow from there, along the edges turned round, is the same one negated.
    into_target = capacities[:, [target]].sum()
    if into_target < capacities[[source], :].sum():
        turned = capacities if is_symmetric else capacities.T.tocsr()
        found = sp.sparse.csgraph.maximum_flow(turned, target, source)
        flow = -found.flow
    else:
        found = sp.sparse.csgraph.maximum_flow(capacities, source, target)
        flow = found.flow
    return int(found.flow_value), sp.sparse.csr_array(flow)


def _check_edge_count(count):
    if count >= 2**30:  # SciPy adds the opposite of each edge, and counts them in 32 bits
        raise NotImplementedError("SciPy cannot find the flow in a graph with 2**30 edges or more")


def _numbers_by_place(tails, heads, n):
    """A number for each of `n` nodes, such that neighbors have numbers near each other.

    Dinic's algorithm tries the edges of a node in the order of the numbers. In this order the paths
    that it finds are side by side, and seldom in each other's way: `antichain_width` of a grid of
    360,000 nodes takes 0.2 seconds, and 10 if the nodes are numbered at random.

    It is the order of a breadth-first search from a node of each component. SciPy's
    `reverse_cuthill_mckee` does as well, but its time grows with the square of a hub's edges.
    """
    shape = n, n
    edges = sp.sparse.csr_array((np.ones(len(tails), np.int8), (tails, heads)), shape=shape)
    _, component = sp.sparse.csgraph.connected_components(edges, directed=False)
    _, first = np.unique(component, return_index=True)
    # A node besides those of the graph leads to the first of each component, so one search does
    indptr = np.append(edges.indptr, edges.nnz + first.size)
    indices = np.append(edges.indices, first)
    edges = sp.sparse.csr_array((np.ones(indices.size, np.int8), indices, indptr), (n + 1, n + 1))
    order = sp.sparse.csgraph.breadth_first_order(
        edges, n, directed=False, return_predecessors=False
    )
    number = np.empty(n, np.int64)
    number[order[1:]] = np.arange(n)
    return number


def _capacities(G, source, target):
    """The capacities as a SciPy array of floats, and the capacity of some cut, which is finite.

    No more than that can flow, so it is as good as inf for an edge that can carry more.
    """
    A = G.get_property("offdiag")  # from a node to itself nothing gets nearer to `target`
    _check_edge_count(A.nvals)
    indptr, indices, capacity = A.to_csr()
    capacity = np.where(capacity > 0, capacity, 0).astype(float)  # 0 also for NaN
    indices, indptr = indices.astype(np.int32), indptr.astype(np.int32)
    capacities = sp.sparse.csr_array((capacity, indices, indptr), shape=A.shape)
    leaves = np.repeat(np.arange(A.nrows) == source, np.diff(indptr))
    limit = min(capacity[leaves].sum(), capacity[indices == target].sum())
    if limit == np.inf:
        unlimited = capacities.copy()
        unlimited.data = capacity == np.inf
        is_reached = _reached(unlimited, source)
        if is_reached[target]:
            raise Unbounded("A path of edges without a limit goes from the source to the target")
        leaves = np.repeat(is_reached, np.diff(indptr)) & ~is_reached[indices]
        limit = capacity[leaves].sum()
    return capacities, limit


def _in_32_bits(capacities, limit):
    """`capacities` as SciPy takes them, and the unit they are in."""
    needs = "SciPy finds the flow in 32-bit integers, and "
    is_over = capacities.data > limit
    data = np.minimum(capacities.data, limit)
    if (is_fraction := data % 1 != 0).any():
        raise NotImplementedError(
            f"{needs}a capacity is {data[is_fraction][0]}. Multiply all of them, such as by 1000, "
            "and round them. The flow grows as much"
        )
    unit = 1
    if limit >= 2**30 - 1:
        if limit < 2**53:  # so that no float was rounded
            data = data.astype(np.int64)
            unit = int(np.gcd.reduce(data))
            data //= unit
        # The capacities of an edge and of its opposite are added
        capacities.data = data + is_over
        if (capacities + capacities.T).max() >= 2**31:
            raise NotImplementedError(
                f"{needs}the capacities are up to {data.max() * unit:.3g}. Divide all of them, "
                "such as by 1000, and round them. The flow shrinks as much"
            )
    capacities.data = (data + is_over).astype(np.int32)  # over `limit`, so that no cut has them
    return capacities, unit
