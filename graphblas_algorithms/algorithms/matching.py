import numpy as np
from graphblas import Matrix, Vector, select

from ._helpers import as_graph, as_undirected_graph

__all__ = ["is_matching", "is_maximal_matching", "is_perfect_matching", "maximal_matching"]


def maximal_matching(G, *, seed=None):
    """Pairs of neighbors, with no node in two of them, that no other edge can be added to.

    There are many pairs, as edges between nodes with few neighbors are taken first, but there may
    be a matching with more: this one has at least half as many as the largest.

    Parameters
    ----------
    G : Graph
        Weights and self-loops are ignored.
    seed : int or numpy.random.Generator, optional
        The same seed gives the same pairs.

    Returns
    -------
    Vector
        At each node that is in a pair, the row number of the other one.
    """
    G = as_undirected_graph(G, values=False)
    u, v, _ = select.triu(G._A, 1).new().to_coo(values=False, sort=False)
    u, v = u.astype(np.int64), v.astype(np.int64)
    degrees = G.get_property("degrees-").to_dense(0)
    # NumPy sorts integers of 16 bits much faster than others
    order = np.random.default_rng(seed).permutation(u.size)
    key = np.minimum(degrees[u] + degrees[v], 2**16 - 1).astype(np.uint16)
    order = order[np.argsort(key[order], kind="stable")]
    u, v = u[order], v[order]
    mate = np.full(len(G), -1)
    first = np.empty(len(G), np.int64)
    # Take every edge that comes before all others at both of its ends. This ends with what going
    # through the edges one at a time gives, and with random ties it takes few rounds.
    while u.size > 0:
        k = np.arange(u.size)
        first[u] = first[v] = u.size
        np.minimum.at(first, u, k)
        np.minimum.at(first, v, k)
        taken = (first[u] == k) & (first[v] == k)
        mate[u[taken]] = v[taken]
        mate[v[taken]] = u[taken]
        left = (mate[u] < 0) & (mate[v] < 0)
        u, v = u[left], v[left]
    ids = np.flatnonzero(mate >= 0)
    return Vector.from_coo(ids, mate[ids], size=len(G), name="maximal_matching")


def is_matching(G, matching):
    """Whether the edges in `matching`, pairs of labels, are edges of `G` that share no node.

    A self-loop is never part of a matching. Edges are read in turn, and the first that rules the
    matching out decides: ValueError if it is not a pair of nodes of `G`, and otherwise False.
    """
    G = as_graph(G, values=False)
    return _matched_ids(G, matching) is not None


def is_maximal_matching(G, matching):
    """Whether `matching` is a matching that no other edge of `G` can be added to."""
    G = as_graph(G, values=False)
    ids = _matched_ids(G, matching)
    if ids is None:
        return False
    free = np.ones(len(G), bool)
    free[ids] = False
    free = np.flatnonzero(free)
    return select.offdiag(G._A[free, free]).new().nvals == 0


def is_perfect_matching(G, matching):
    """Whether `matching` is a matching that has every node of `G`."""
    G = as_graph(G, values=False)
    ids = _matched_ids(G, matching)
    return ids is not None and len(ids) == len(G)


def _matched_ids(G, matching):
    """The ids of the nodes that `matching` covers, or None if it is not a matching of `G`."""
    key_to_id = G._key_to_id
    rows, cols, matched = [], [], set()
    bad = None
    disjoint = True
    for edge in matching:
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
