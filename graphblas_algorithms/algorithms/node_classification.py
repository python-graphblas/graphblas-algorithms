import numpy as np
from graphblas import Matrix, Vector, agg, binary, monoid, select
from graphblas.semiring import plus_times

from ._helpers import as_undirected_graph, check_real

__all__ = ["classify_nodes"]


def classify_nodes(G, labels, *, alpha=None, max_iter=30):
    """The label each node is likely to have, given the labels of a few of them.

    Neighbors tend to have the same label. So the known labels spread along the edges, and a node
    gets the one that reaches it most strongly.

    Parameters
    ----------
    G : Graph
        A neighbor counts as much as the weight of the edge to it, which may not be negative.
    labels : Vector of int
        The known labels, which are numbers from 0, with no entry at the other nodes.
    alpha : float, optional
        By default, known labels stay as they are, and each other node takes the average of its
        neighbors in every step (Zhu, Ghahramani and Lafferty, 2003). With a number between 0 and
        1, a known label can be outvoted, which helps if some are wrong. `alpha` is then the share
        of the neighbors in what a node has, and neighbors with many edges count for less (Zhou et
        al., 2004).
    max_iter : int
        How many steps to take. A label gets at most `max_iter - 1` edges away from where it is
        known.

    Returns
    -------
    Vector
        A label for each node that one reaches, with no entry at any other. Of several that reach
        it as strongly, any of them.
    """
    G = as_undirected_graph(G)
    check_real(G._A, "The edge weights")
    A = G._A.dup(float)
    if A.reduce_scalar(monoid.min).get(0) < 0:
        raise ValueError("Negative weights are not supported")
    ids, known = labels.to_coo()
    if known.size and known.min() < 0:
        raise ValueError(f"labels must not be negative; got {known.min()}")
    degrees = A.reduce_rowwise(monoid.plus).new()
    if alpha is None:
        given = 1.0
        # A node whose label is known takes nothing from its neighbors
        scale = select.valuegt(degrees, 0).new(mask=~labels.S)
        step = plus_times((1 / scale).new().diag() @ A).new()
    else:
        given = 1.0 - alpha
        scale = (select.valuegt(degrees, 0).new() ** -0.5).new().diag()
        step = plus_times(plus_times(scale @ A).new() @ scale).new()
        step *= alpha
    n_labels = int(known.max(initial=0)) + 1
    given = Matrix.from_coo(ids, known, given, nrows=len(G), ncols=n_labels)
    scores = Matrix(float, len(G), n_labels)
    for _ in range(max_iter):
        scores = plus_times(step @ scores).new()
        scores(binary.plus) << given
    scores = select.valuegt(scores, 0).new()
    return scores.reduce_rowwise(agg.argmax).new(int, name="classify_nodes")
