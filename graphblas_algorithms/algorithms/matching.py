import numpy as np
from graphblas import Matrix, select

from ._helpers import as_graph

__all__ = ["is_matching", "is_maximal_matching", "is_perfect_matching"]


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
