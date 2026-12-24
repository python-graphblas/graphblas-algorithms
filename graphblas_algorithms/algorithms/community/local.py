from operator import index
from typing import NamedTuple

import numpy as np
from graphblas import Matrix, Vector, monoid, select

from .._helpers import as_undirected_graph, check_not_negative, rowwise
from ..link_analysis._push import push, seed_columns

__all__ = ["local_cluster"]

_ALPHA = 0.85
# How far a search goes, in times the edges of a group of `size` nodes. With 10 it finds groups that
# stand out little less often, and 100 takes twice the time to find few more.
_REACH = 30
_ENTRIES_PER_CHUNK = 2**22


class LocalClusters(NamedTuple):
    members: Matrix
    conductance: Vector


def local_cluster(G, seeds, size, *, weighted=True):
    """The group of nodes around each seed, found without reading the rest of the graph.

    A group has many edges inside and few to other nodes. Its conductance says how few: the edges
    that leave it over all the ends of edges at its nodes, or at the other nodes if those have
    fewer. It is from 0 for none to 1 for all.

    Parameters
    ----------
    G : Graph
        A larger weight ties two nodes more closely. ValueError is raised if a weight is negative
        or not finite.
    seeds : list of nodes, or Matrix
        A list gives a group for each of its nodes. For a group around several nodes together, pass
        a Matrix with a row for each group and a column for each node, with entries, such as 1, at
        the nodes to start from.
    size : int
        The most nodes that a group may have. Two to four times the size you expect finds a group
        best. With less there is no room for a few wrong nodes among the right ones, and with much
        more it may be several groups together, even most of the graph. So do not ask for more than
        you want.
    weighted : bool
        `weighted=False` leaves out the weights, so each edge counts as 1.

    Returns
    -------
    members : Matrix
        A row for each seed and a column for each node, True where the node is in the group. A seed
        is in its own group. One of several seeds may not be, if it is far from the others.
    conductance : Vector
        That of each group, as `ga.conductance` has it with the same `weighted`. There is no
        entry for a seed without edges, whose group is the seed alone.

    Notes
    -----
    Always look at the conductance, for a group is returned even where there is none. Near 0 it
    stands out clearly. Above 0.5 more edges leave the smaller side than stay in it, and another
    seed in the same group may give another answer.

    Groups may overlap, and need not cover the graph. For a community for every node use
    `label_propagation`.

    The first call on a graph adds up the weights at every node. After that the time for a seed
    grows with `size` and little with the graph: up to 13 ms on graphs of 4 and 15 million edges
    with a `size` of up to 1,000, and less for each of many seeds in one call.

    The names of the nodes in the group of the first seed:

        ids, _ = members[0, :].new().to_coo(values=False)
        G.list_to_keys(ids)

    This takes the nodes in the order of their rank in `approximate_personalized_pagerank`, over
    their degree. Its `alpha` is 0.85, and its `epsilon` about `1 / (5 * size * d)`, where `d` is
    the mean number of neighbors. Of the groups that are the first nodes in that order, it returns
    the one with the least conductance.

    References
    ----------
    R. Andersen, F. Chung and K. Lang, "Local Graph Partitioning using PageRank Vectors", 2006.
    """
    size = index(size)
    if size < 1:
        raise ValueError(f"size must be at least 1; got {size}")
    G = as_undirected_graph(G, weighted=weighted)
    check_not_negative(G)
    P = select.valuene(seed_columns(G, seeds).T.new(), 0).new(name="seeds")
    k, n = P.shape
    members = Matrix(bool, k, n, name="members")
    if k == 0 or n == 0:
        return LocalClusters(members, Vector(float, k, name="conductance"))
    size = min(size, n)
    A = G.get_property("offdiag")
    links, volumes, per_node = G._cacheit("links_and_volumes", _links_and_volumes, G)
    total = volumes.sum()
    if not np.isfinite(total):
        raise ValueError("The weights and their sum must be finite")

    # A rank to start with, in edges, so that every seed gets past its own neighbors
    row, seed, _ = rowwise(P).to_coo(values=False)
    row = row.astype(np.int64)  # older versions of NumPy need it for `bincount`
    own = np.bincount(row, volumes[seed], minlength=k) / per_node
    start = _REACH * (1 - _ALPHA) * (A.nvals / max(np.count_nonzero(links), 1) + 1) * (size + own)
    single = np.bincount(row, minlength=k) == 1
    alone = np.where(single, seed[np.searchsorted(row, np.arange(k))], n)

    groups = []
    conductance = np.empty(k)
    step = max(1, _ENTRIES_PER_CHUNK // (_REACH * size))
    for first in range(0, k, step):
        rows = slice(first, first + step)
        ranks = push(G, P[rows, :].new(), 1.0, _ALPHA, Vector.from_dense(start[rows]))
        # An edge of weight 0 leads to a rank of 0
        row, ids, rank = rowwise(select.valuegt(ranks, 0).new()).to_coo()
        ends = np.searchsorted(row, np.arange(ranks.nrows + 1))
        for i in range(ranks.nrows):
            found = slice(ends[i], ends[i + 1])
            # The seed comes first of its own accord, but for what the search leaves out
            closer = np.where(ids[found] == alone[first + i], np.inf, rank[found])
            order = ids[found][np.argsort(-closer, kind="stable")[:size]]
            count, conductance[first + i] = _sweep(A, order, links, volumes, total)
            groups.append(order[:count])
    rows = np.repeat(np.arange(k), [len(group) for group in groups])
    members << Matrix.from_coo(rows, np.concatenate(groups), True, nrows=k, ncols=n)
    known = np.flatnonzero(~np.isnan(conductance))
    return LocalClusters(
        members, Vector.from_coo(known, conductance[known], size=k, name="conductance")
    )


def _links_and_volumes(G):
    """The weight of the edges from each node to others, its volume, and the mean of the volumes.

    A volume counts a self-loop twice, as `volume` does. Nodes of volume 0 are not in the mean.
    """
    links = G.get_property("offdiag").reduce_rowwise(monoid.plus[float]).new().to_dense(0)
    volumes = links
    if G.get_property("has_self_edges"):
        volumes = links + 2 * G.get_property("diag").dup(float).to_dense(0)
    return links, volumes, volumes.sum() / max(np.count_nonzero(volumes), 1) or 1.0


def _sweep(A, order, links, volumes, total):
    """How many nodes from the start of `order` have the least conductance, and what that is."""
    before = select.tril(A[order, order].new(), -1).new()
    before = before.reduce_rowwise(monoid.plus[float]).new().to_dense(0)
    cut = np.cumsum(links[order] - 2 * before).clip(0)
    volume = np.cumsum(volumes[order])
    rest = total - volume
    conductance = np.full(len(order), np.nan)
    # All of the graph is no group, though rounding may leave a little of its volume
    split = (volume > 0) & (rest > 1e-12 * total)
    np.divide(cut, np.minimum(volume, rest), out=conductance, where=split)
    if not split.any():
        return 1, np.nan
    best = int(np.nanargmin(conductance))
    return best + 1, conductance[best]
