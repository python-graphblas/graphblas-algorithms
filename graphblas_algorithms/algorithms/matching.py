import numpy as np
from graphblas import Matrix, Vector, binary, select
from graphblas.core.matrix import TransposedMatrix
from graphblas.core.utils import output_type

from graphblas_algorithms.classes.graph import Graph

from ._helpers import as_graph, as_undirected_graph, check_argument, check_real, rowwise
from ._turns import degree_steps

__all__ = ["is_matching", "is_maximal_matching", "is_perfect_matching", "maximal_matching"]


def maximal_matching(G, *, weighted=False, seed=None):
    """Pairs of neighbors, with no node in two of them, that no other edge can be added to.

    There are many pairs, as edges between nodes with few neighbors are taken first, but there may
    be a matching with more: this one has at least half as many as the largest. If `G` is bipartite,
    `ga.bipartite.maximum_matching` finds a largest one. For any graph NetworkX has
    `nx.max_weight_matching(G, maxcardinality=True, backend="networkx")`.

    Parameters
    ----------
    G : Graph
        Self-loops are ignored.
    weighted : bool
        Whether to take the heaviest edges first, and those between nodes with few neighbors only
        among equals. If no weight is negative, those of the pairs then add up to at least half of
        the most that any matching has. ValueError is raised if a weight is NaN.
    seed : int or numpy.random.Generator, optional
        The same seed gives the same pairs.

    Returns
    -------
    Vector
        At each node that is in a pair, the row number of the other one;
        `G.vector_to_dict(pairs, values_are_keys=True)` gives the labels.

    Notes
    -----
    The two nodes of a pair hold each other's number, so the result is not a label for each pair.
    To make a smaller graph of much the same shape, merge each pair into one node, which here gets
    the lower row number of the two as its label:

        labels = gb.Vector.from_dense(np.arange(len(G)))
        labels(gb.binary.min) << ga.maximal_matching(G, weighted=True)
        smaller = ga.contract(G, labels)
    """
    G = as_undirected_graph(G)
    if weighted:
        check_real(G._A, "The edge weights")
    u, v, weights = rowwise(select.triu(G._A, 1).new()).to_coo(values=weighted)
    u, v = u.astype(np.int64), v.astype(np.int64)
    degrees = G.get_property("degrees-").to_dense(0)
    order = np.random.default_rng(seed).permutation(u.size)
    steps = degree_steps(degrees[u] + degrees[v])
    order = order[np.argsort(steps[order], kind="stable")]
    if weighted:
        if weights.dtype.kind == "f" and np.isnan(weights).any():
            raise ValueError("The edge weights must not be NaN")
        order = order[::-1]  # and back below, so that equals stay in order
        order = order[np.argsort(weights[order], kind="stable")][::-1]
    mate = _take_in_turn(u[order], v[order], len(G))
    ids = np.flatnonzero(mate >= 0)
    return Vector.from_coo(ids, mate[ids], size=len(G), name="maximal_matching")


def _take_in_turn(u, v, n):
    """The partner of each node, or -1, if each edge in turn is taken unless an end has a partner.

    A round takes every edge that comes before all others at both of its ends, which gives the same
    pairs. In random order there are few rounds. But where the edges of a path come one after the
    other, a round takes one of them, so a loop takes over when a round gets rid of few edges.
    """
    mate = np.full(n, -1)
    first = np.empty(n, np.int64)
    before = np.inf
    while 0 < u.size <= 0.75 * before:
        before = u.size
        k = np.arange(u.size)
        first[u] = first[v] = u.size
        np.minimum.at(first, u, k)
        np.minimum.at(first, v, k)
        taken = (first[u] == k) & (first[v] == k)
        mate[u[taken]] = v[taken]
        mate[v[taken]] = u[taken]
        left = (mate[u] < 0) & (mate[v] < 0)
        u, v = u[left], v[left]
    if u.size > 0:
        mate = mate.tolist()
        for i, j in zip(u.tolist(), v.tolist(), strict=True):
            if mate[i] < 0 and mate[j] < 0:
                mate[i] = j
                mate[j] = i
        mate = np.array(mate)
    return mate


def is_matching(G, matching):
    """Whether the edges in `matching` are edges of `G` that share no node.

    `matching` holds pairs of labels, or is a graph, whose edges are the pairs. Or it has the rows
    of `G`: a Matrix with an entry for each pair, either way round, or a Vector as
    `maximal_matching` returns, with the row number of the other node at each node of a pair. A
    self-loop is never part of a matching. Edges are read in turn, and the first that rules the
    matching out decides: ValueError if it is not a pair of nodes of `G`, and otherwise False.
    """
    G = as_graph(G)
    return _matched_ids(G, matching) is not None


def is_maximal_matching(G, matching):
    """Whether `matching` is a matching that no other edge of `G` can be added to."""
    G = as_graph(G)
    ids = _matched_ids(G, matching)
    if ids is None:
        return False
    free = np.ones(len(G), bool)
    free[ids] = False
    free = np.flatnonzero(free)
    return select.offdiag(G._A[free, free]).new().nvals == 0


def is_perfect_matching(G, matching):
    """Whether `matching` is a matching that has every node of `G`."""
    G = as_graph(G)
    ids = _matched_ids(G, matching)
    return ids is not None and len(ids) == len(G)


def _matched_ids(G, matching):
    """The ids of the nodes that `matching` covers, or None if it is not a matching of `G`."""
    if by_row(matching):
        ids, mates = other_ends(G, matching, "matching")
        mate = np.full(len(G), -1)
        mate[ids] = mates
        if (mates == ids).any() or (mate[mates] != ids).any():
            return None
        P = Matrix.from_coo(ids, mates, True, nrows=len(G), ncols=len(G))
        found = binary.pair(P & G._A).new()
        if G.is_directed():  # an edge either way joins the two
            found << binary.any(found | found.T)
        return ids if found.nvals == len(ids) else None
    key_to_id = G._key_to_id
    rows, cols, matched = [], [], set()
    bad = None
    disjoint = True
    for edge in as_pairs(matching, "matching"):
        if len(edge) != 2:
            bad = f"matching has non-2-tuple edge {edge}"
            break
        u, v = edge
        if u not in G or v not in G:
            bad = f"matching contains edge {edge} with node not in G"
            break
        i, j = key_to_id[u], key_to_id[v]
        if i == j or i in matched or j in matched:
            disjoint = False
            break
        rows.append(i)
        cols.append(j)
        matched.update((i, j))
    # The edges before the one that stopped the loop are looked up together. One that `G` lacks
    # comes first, so it decides.
    if rows:
        P = Matrix.from_coo(rows, cols, True, nrows=len(G), ncols=len(G))
        if P.dup(mask=G._A.S).nvals < len(rows):
            return None
    if bad is not None:
        raise ValueError(bad)
    return list(matched) if disjoint else None


def as_pairs(pairs, name):
    """`pairs`, or the edges if it is a graph, which is iterated over by its nodes."""
    if isinstance(pairs, Graph):
        return pairs.edges
    if isinstance(pairs, dict):
        raise TypeError(
            f"`{name}` must hold pairs of labels, and a dict is read by its keys; give `.items()`"
        )
    return pairs


def by_row(pairs):
    """Whether `pairs` has the rows of the graph and no labels: see `other_ends`."""
    return output_type(pairs) in {Vector, Matrix, TransposedMatrix}


def other_ends(G, pairs, name):
    """The row numbers of the nodes in `pairs`, and those of the other ends.

    `pairs` is a Vector with the other ends as its values, or a Matrix with an entry for each pair,
    either way round.
    """
    if output_type(pairs) is not Vector:
        if pairs.shape != G._A.shape:
            raise ValueError(f"`{name}` is {pairs.shape}, but the graph has {len(G)} nodes")
        ids, ends, _ = binary.any(pairs | pairs.T).new().to_coo(values=False)
        return ids.astype(np.int64), ends.astype(np.int64)
    check_argument(G, pairs, name)
    ids, ends = pairs.to_coo()
    if ends.dtype.kind not in "iu":
        raise TypeError(
            f"`{name}` must hold row numbers, as from maximal_matching; got {ends.dtype}"
        )
    if ends.size and not 0 <= ends.min() <= ends.max() < len(G):
        raise ValueError(f"`{name}` has a row number that is not of a node of the graph")
    return ids.astype(np.int64), ends.astype(np.int64)
