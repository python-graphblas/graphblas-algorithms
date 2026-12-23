from itertools import count

import numpy as np
from graphblas import Matrix, Vector, binary, monoid, select

from graphblas_algorithms.classes import Graph

from .._helpers import as_graph, check_real
from ..independent_set import greedy_color

__all__ = ["label_propagation"]


def label_propagation(
    G, *, weighted=False, self_loops=False, ties="random", max_iter=None, seed=None
):
    """Communities where each node has the label most common among its neighbors.

    Each node starts with a label of its own, and they take turns to follow their neighbors until
    every label is one of the most common around its node. Labels settle within groups that have
    many more edges inside than out; where groups stand out less, one label can take over most of
    the graph. `modularity` measures how good the answer is, and is 0 for a single community. Give
    it the same `weighted`, as its default is True.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        In a directed graph both ends of an edge are neighbors, twice if there is an edge each
        way.
    weighted : bool
        Whether a neighbor counts as much as the weight of the edge to it, or 1. An infinite weight
        is more than all others together. With negative weights the labels might never settle, so
        ValueError is raised.
    self_loops : bool
        Whether a node with a self-loop is a neighbor of its own. One that outweighs the node's
        other edges, as on the diagonal of a correlation matrix, leaves the node by itself.
    ties : {"random", "stay", "largest"}
        What a node does where several labels are the most common. "random" takes any of them, and
        finds groups best where they stand out little. The others keep the node's label if it is
        one of them. If not, "stay" takes any, which leaves more and smaller communities, and
        "largest" takes the largest, which needs no `seed` but can join groups that "random" tells
        apart.
    max_iter : int, optional
        Stop after each node has had this many turns, even if some labels have not settled.
    seed : int or numpy.random.Generator, optional
        The same seed gives the same communities.

    Returns
    -------
    Vector
        An integer for every node: the smallest row number in its community. A node without
        neighbors is one of its own.

    Examples
    --------
    Two groups of three friends, with one friendship between them. Each group is named after one of
    its nodes:

    >>> import graphblas_algorithms as ga
    >>> one = ["ann", "ann", "bob", "cat", "dan", "dan", "eve"]
    >>> other = ["bob", "cat", "cat", "dan", "eve", "fay", "fay"]
    >>> friends = ga.Graph.from_edges(one, other)
    >>> labels = ga.label_propagation(friends, ties="largest")
    >>> friends.vector_to_dict(labels, values_are_keys=True)
    {'ann': 'ann', 'bob': 'ann', 'cat': 'ann', 'dan': 'dan', 'eve': 'dan', 'fay': 'dan'}
    """
    if ties not in {"random", "stay", "largest"}:
        raise ValueError(f'ties must be "random", "stay" or "largest"; got {ties!r}')
    votes = _votes(G, weighted, self_loops)
    n = votes.nrows
    rng = np.random.default_rng(seed)
    # Neighbors have different colors, so the nodes of one color can move at once
    color = greedy_color(Graph._of(votes, "weight")).to_dense()
    turns = np.split(np.argsort(color, kind="stable"), np.cumsum(np.bincount(color))[:-1])
    label = np.arange(n)
    waiting = np.ones(n, bool)
    for _ in count() if max_iter is None else range(max_iter):
        if not waiting.any():
            break
        for ids in turns:
            ids = ids[waiting[ids]]
            if ids.size == 0:
                continue
            waiting[ids] = False
            row, neighbor, weight = votes[ids, :].new().to_coo()
            totals = Matrix.from_coo(
                row, label[neighbor], weight, nrows=ids.size, ncols=n, dup_op=binary.plus
            )
            old = label[ids]
            new = _most_common(totals, old, ties, rng)
            label[ids] = new
            # A neighbor must look again, unless the node has come to share its label
            unsure = (new != old)[row] & (new[row] != label[neighbor])
            waiting[neighbor[unsure]] = True
    _, first, community = np.unique(label, return_index=True, return_inverse=True)
    return Vector.from_dense(first[community], name="label_propagation")


def _votes(G, weighted, self_loops):
    """What each neighbor's label counts for, as a symmetric Matrix."""
    G = as_graph(G, weighted=weighted)
    votes = G._A if self_loops else G.get_property("offdiag")
    if weighted:
        check_real(votes, "The edge weights")
        if G.get_property("has_negative_edges+" if self_loops else "has_negative_edges-"):
            raise ValueError(
                "Labels might never settle with negative weights. Leave those edges out, or use "
                "the absolute values of the weights"
            )
        votes = select.valuegt(votes.dup(float), 0).new()  # nor NaN, or labels never settle
        if votes.reduce_scalar().get(0) == np.inf:
            # Infinite sums, also of weights too large to add up, are all equal, and to take any of
            # them never settles either. So make each weight small enough that no sum is infinite,
            # and what was infinite still more than all others. Powers of 2 lose no digits.
            scale = 2.0 ** -(votes.nvals.bit_length() + 1)
            votes *= scale**2
            votes << binary.min(votes, np.finfo(float).max * scale)
    if G.is_directed():
        votes = monoid.plus(votes | votes.T).new()
    return votes


def _most_common(totals, old, ties, rng):
    """The label with the greatest total in each row, or `old` in a row without any."""
    most = totals.reduce_rowwise(monoid.max).new()
    if totals.dtype.np_type.kind == "f":
        most *= 1 - 1e-12  # rounding must not make two nodes change places for ever
    row, best, _ = select.valueeq(binary.le(most & totals), True).new().to_coo()
    # NumPy counts unsigned ids only from version 2.3 on
    counts = np.bincount(row.astype(np.int64), minlength=len(old))
    place = counts - 1 if ties == "largest" else (rng.random(len(old)) * counts).astype(int)
    place += np.cumsum(counts) - counts
    new = old.copy()
    new[counts > 0] = best[place[counts > 0]]
    if ties != "random":
        stays = row[best == old[row]]
        new[stays] = old[stays]
    return new
