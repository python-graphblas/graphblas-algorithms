import numpy as np
from graphblas import Vector, binary, monoid, unary
from graphblas.semiring import plus_times

from .._helpers import as_graph, as_sparse

__all__ = ["voterank"]


def voterank(G, k=None):
    """The most influential nodes, each chosen for what it adds to those before it.

    Every node votes for the nodes that have an edge to it, and the one with the most votes is
    chosen. It votes no more, and the vote of each node it has an edge to counts for less from then
    on, by 1 divided by the average degree. This spreads the choice over the graph, where the nodes
    of highest degree may be next to each other (Zhang et al., 2016).

    Parameters
    ----------
    G : Graph, DiGraph or Matrix
        Weights are ignored.
    k : int, optional
        How many nodes to choose, by default as many as get votes. Each takes a time that grows with
        the number of nodes.

    Returns
    -------
    Vector
        The row numbers of the nodes in the order of choice. Of several with the most votes, the
        one with the smallest row number comes first.
    """
    G = as_graph(G)
    n = len(G)
    A = unary.one[int](G._A).new()
    if G.is_directed():
        AT = unary.one[int](G.get_property("AT")).new()
    else:
        A(binary.plus) << unary.one[int](G.get_property("diag").diag())  # a self-loop has two ends
        AT = A
    AT = as_sparse(AT)
    votes = A.reduce_rowwise(monoid.plus).new().to_dense(0)
    total = int(votes.sum())
    # Count in units of 1 / total, where all numbers are integers: a vote loses n / total at a time
    votes = votes * total
    worth = np.full(n, total)
    indptr, indices, _ = A.to_csr()
    indices = indices.astype(np.int64)
    chosen = []
    for _ in range(n if k is None else min(k, n)):
        i = int(votes.argmax())
        if votes[i] <= 0:
            break
        chosen.append(i)
        ids = indices[indptr[i] : indptr[i + 1]]
        own, worth[i] = worth[i], 0
        lost = np.minimum(worth[ids], n)
        worth[ids] -= lost
        less = lost > 0
        lost = Vector.from_coo(np.append(ids[less], i), np.append(lost[less], own), size=n)
        ids, lost = plus_times(lost @ AT).new().to_coo()
        votes[ids] -= lost
        votes[i] = 0
    return Vector.from_dense(np.array(chosen, np.int64), name="voterank")
