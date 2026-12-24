from graphblas import Matrix, Vector, agg, binary, monoid, select
from graphblas.semiring import plus_times

from ._helpers import as_undirected_graph, check_not_negative, check_size, new_sparse

__all__ = ["classify_nodes"]


def classify_nodes(G, labels, *, weighted=True, alpha=None, max_iter=30):
    """The label each node is likely to have, given the labels of a few of them.

    Neighbors tend to have the same label. So each node has a score for each label. Scores come from
    the nodes whose label is known and spread along the edges. In the end, a node gets the label
    with its highest score.

    Parameters
    ----------
    G : Graph
        A neighbor counts as much as the weight of the edge to it, which may not be negative.
    labels : Vector of int
        The known labels, numbers from 0 to 2**60 - 1, with no entry at the other nodes. If they are
        in a dict by node, use `G.dict_to_vector(labels, dtype=int)`.
    weighted : bool
        `weighted=False` leaves out the weights, so each edge counts as 1.
    alpha : float, optional
        By default, known labels stay as they are, and in each step the scores of every other node
        become the average of its neighbors' scores (the harmonic function of Zhu, Ghahramani and
        Lafferty, 2003).

        With a number between 0 and 1, a known label can be outvoted, which helps if some are
        wrong. All scores start as 0. In each step, a node's scores become `alpha` times the sum of
        its neighbors' scores, and the one for the label it is known to have gets `1 - alpha` more.
        In the sum, the score that comes along an edge is divided by the square root of the degrees
        of both nodes, so neighbors with many edges count for less (label spreading, Zhou et al.,
        2004).
    max_iter : int
        How many steps to take. A label gets at most `max_iter - 1` edges away from where it is
        known.

    Returns
    -------
    Vector
        A label for each node that one reaches, with no entry at any other. Of several labels with
        the same score, any of them.
    """
    G = as_undirected_graph(G, weighted=weighted)
    if not isinstance(labels, Vector) or labels.dtype.np_type.kind not in "biu":
        got = labels.dtype if isinstance(labels, Vector) else type(labels).__name__
        raise TypeError(
            "Expected labels as a Vector of int, G.dict_to_vector({node: label}, dtype=int); "
            f"got {got}"
        )
    check_size(G, labels, "labels")
    if alpha is not None and not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be between 0 and 1; got {alpha}")
    check_not_negative(G)
    A = G._A.dup(float)
    ids, known = labels.to_coo()
    # They are columns of a matrix, which has at most 2**60
    if (wrong := known[(known < 0) | (known >= 2**60)]).size:
        raise ValueError(f"labels must be from 0 to 2**60 - 1; got {wrong[0]}")
    degrees = A.reduce_rowwise(monoid.plus).new()
    if alpha is None:
        given = 1.0
        # A node whose label is known takes nothing from its neighbors
        scale = select.valuegt(degrees, 0).new(mask=~labels.S)
        step = new_sparse(plus_times((1 / scale).new().diag() @ A))
    else:
        given = 1.0 - alpha
        scale = (select.valuegt(degrees, 0).new() ** -0.5).new().diag()
        step = new_sparse(plus_times(plus_times(scale @ A).new() @ scale))
        step *= alpha
    n_labels = int(known.max(initial=0)) + 1
    given = Matrix.from_coo(ids, known, given, nrows=len(G), ncols=n_labels)
    scores = Matrix(float, len(G), n_labels)
    for _ in range(max_iter):
        scores = plus_times(step @ scores).new()
        scores(binary.plus) << given
    scores = select.valuegt(scores, 0).new()
    return scores.reduce_rowwise(agg.ss.argmax).new(int, name="classify_nodes")
