import numpy as np
from graphblas import Matrix, Vector, binary, indexunary, monoid, select, unary
from graphblas.semiring import plus_first

from graphblas_algorithms.classes import Graph

from .._helpers import as_graph, check_real, float_type
from ..independent_set import greedy_color

__all__ = ["label_propagation", "settled_label_propagation"]


def label_propagation(G, *, weighted=False, max_iter=10):
    """Communities found by letting each node follow most of its neighbors.

    Each node starts with a label of its own. In every round all nodes at once take the label most
    common among their neighbors, the smallest of equals. Labels settle within groups that have
    many more edges inside than out. It is fast and rough: where groups stand out less, one label
    can take over the whole graph. `modularity(G, label_propagation(G))` measures how good the
    answer is; it is 0 for a single community.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        In a directed graph both ends of an edge are neighbors, twice if there is an edge each
        way. Self-loops are ignored.
    weighted : bool
        Whether a neighbor counts as much as the weight of the edge to it, or 1.
    max_iter : int
        The number of rounds, fewer if no label changes. More need not be better, and some nodes
        may swap labels for ever, unlike in `settled_label_propagation`.

    Returns
    -------
    Vector
        An integer for every node, equal for the nodes of a community: the row number of the node
        the label started from. A node without neighbors keeps its own.
    """
    votes = _votes(G, weighted)
    n = votes.nrows
    rows = np.arange(n + 1, dtype=np.uint64)
    label = np.arange(n)
    for _ in range(max_iter):
        labeled = Matrix.from_csr(rows, label, True, ncols=n)  # node j has an entry at its label
        totals = plus_first(votes @ labeled).new()
        most = totals.reduce_rowwise(monoid.max).new()
        winners = select.valueeq(binary.eq(most & totals), True).new()
        winner = indexunary.colindex(winners).new().reduce_rowwise(monoid.min).new()
        previous = label
        label = winner.to_dense(-1)
        label = np.where(label < 0, previous, label)
        if np.array_equal(label, previous):
            break
    return Vector.from_dense(label, name="label_propagation")


def settled_label_propagation(G, *, weighted=False, ties="stay", seed=None):
    """Communities where each node has the label most common among its neighbors.

    As in `label_propagation`, each node starts with a label of its own and follows its neighbors.
    But no two neighbors move at the same time, and the nodes move until every label is one of
    the most common around its node. That takes longer, and mostly gives better communities.

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        In a directed graph both ends of an edge are neighbors, twice if there is an edge each
        way. Self-loops are ignored.
    weighted : bool
        Whether a neighbor counts as much as the weight of the edge to it, or 1. With negative
        weights the labels might never settle, so ValueError is raised.
    ties : {"stay", "random", "largest"}
        What a node does where several labels are the most common. With "stay" it keeps its label
        if it can, and otherwise takes any. With "random" it takes any, so small communities merge
        more often. With "largest" it keeps its label if it can, and otherwise takes the largest,
        so the answer depends on the order of the nodes.
    seed : int or numpy.random.Generator, optional
        The same seed gives the same communities.

    Returns
    -------
    Vector
        An integer for every node, equal for the nodes of a community: the row number of the node
        the label started from. A node without neighbors keeps its own.
    """
    if ties not in {"stay", "random", "largest"}:
        raise ValueError(f'ties must be "stay", "random" or "largest"; got {ties!r}')
    votes = _votes(G, weighted)
    if votes.reduce_scalar(monoid.min).get(0) < 0:
        raise ValueError("labels might never settle with negative weights")
    n = votes.nrows
    rng = np.random.default_rng(seed)
    color = greedy_color(Graph(votes), seed=rng).to_dense()
    turns = np.split(np.argsort(color, kind="stable"), np.cumsum(np.bincount(color))[:-1])
    label = np.arange(n)
    waiting = np.ones(n, bool)
    while waiting.any():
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
    return Vector.from_dense(label, name="settled_label_propagation")


def _votes(G, weighted):
    """What each neighbor's label counts for, as a symmetric Matrix without self-loops."""
    G = as_graph(G, values=weighted)
    A = G.get_property("offdiag")
    if weighted:
        check_real(A, "The edge weights")
    votes = A.dup(float_type(A)) if weighted else unary.one[int](A).new()
    if G.is_directed():
        votes = monoid.plus(votes | votes.T).new()
    return votes


def _most_common(totals, old, ties, rng):
    """The label with the greatest total in each row, or `old` in a row without any."""
    most = totals.reduce_rowwise(monoid.max).new()
    if totals.dtype.np_type.kind == "f":
        most *= 1 - 1e-12  # rounding must not make two nodes change places for ever
    row, best, _ = select.valueeq(binary.le(most & totals), True).new().to_coo()
    counts = np.bincount(row, minlength=len(old))
    place = counts - 1 if ties == "largest" else (rng.random(len(old)) * counts).astype(int)
    place += np.cumsum(counts) - counts
    new = old.copy()
    new[counts > 0] = best[place[counts > 0]]
    if ties != "random":
        stays = row[best == old[row]]
        new[stays] = old[stays]
    return new
