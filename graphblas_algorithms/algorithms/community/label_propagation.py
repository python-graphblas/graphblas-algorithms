import numpy as np
from graphblas import Matrix, Vector, binary, indexunary, monoid, select, unary
from graphblas.semiring import plus_first

from .._helpers import as_graph, check_real, float_type

__all__ = ["label_propagation"]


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
        may swap labels for ever.

    Returns
    -------
    Vector
        An integer for every node, equal for the nodes of a community: the row number of the node
        the label started from. A node without neighbors keeps its own.
    """
    G = as_graph(G, values=weighted)
    A = G.get_property("offdiag")
    if weighted:
        check_real(A, "The edge weights")
    votes = A.dup(float_type(A)) if weighted else unary.one[int](A).new()
    if G.is_directed():
        votes = monoid.plus(votes | votes.T).new()
    n = A.nrows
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
