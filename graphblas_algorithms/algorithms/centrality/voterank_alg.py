from heapq import heapify, heappop, heappush
from operator import index

import numpy as np
from graphblas import binary, monoid, unary

from .._helpers import as_graph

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
        How many nodes to choose, by default as many as get votes.

    Returns
    -------
    list
        The labels of the nodes in the order of choice. Of several with the most votes, the one with
        the smallest row number comes first.
    """
    G = as_graph(G)
    n = len(G)
    k = n if k is None else index(min(k, n))
    A = unary.one[int](G._A).new()
    if not G.is_directed():
        A(binary.plus) << unary.one[int](G.get_property("diag").diag())  # a self-loop has two ends
    votes = A.reduce_rowwise(monoid.plus).new().to_dense(0)
    total = int(votes.sum())
    # Count in units of 1 / total, where all numbers are integers: a vote loses n / total at a time
    votes = votes * total
    worth = np.full(n, total)
    starts, neighbors, times = A.to_csr()
    neighbors = neighbors.astype(np.int64)
    starts_in, voters = starts, neighbors
    if G.is_directed():  # where each of `times` is 1
        starts_in, voters, _ = G.get_property("AT").to_csr()
        voters = voters.astype(np.int64)
    chosen = []
    # Votes only fall, so the first of the heap has the most if its own have not since it went in
    heap = [(-count, i) for i, count in enumerate(votes.tolist()) if count]
    heapify(heap)
    while heap and len(chosen) < k:
        count, i = heappop(heap)
        if votes[i] != -count:
            if votes[i] > 0:
                heappush(heap, (-int(votes[i]), i))
            continue
        chosen.append(i)
        ids = neighbors[starts[i] : starts[i + 1]]
        own, worth[i] = worth[i], 0
        lost = np.minimum(worth[ids], n)
        worth[ids] -= lost
        for node, less in zip([i, *ids.tolist()], [own, *lost.tolist()], strict=True):
            if less:
                row = slice(starts_in[node], starts_in[node + 1])
                votes[voters[row]] -= less * times[row]
        votes[i] = 0
    return G.list_to_keys(chosen)
