import numpy as np
from graphblas import Vector, agg, monoid, select

from .._helpers import as_graph
from ..shortest_paths._distance_batches import distance_batches
from ..shortest_paths._hop_counts import hop_counts
from ..shortest_paths._lengths import equal_weight, reverse

__all__ = ["closeness_centrality"]


def closeness_centrality(G, nodes=None, *, weighted=True, wf_improved=True):
    """How near each node is to the others: 1 over the mean length of the paths that lead to it.

    The mean is over the nodes that reach it. With `wf_improved`, the value is multiplied by their
    share of all other nodes, or a node in a small piece of the graph would seem near to everyone
    (Wasserman and Faust). The result is a float Vector, in which a node has no entry if nothing
    reaches it, or if the lengths do not add up to more than 0. `nodes`, a list of distinct labels
    or a Vector, says which nodes to score, by default all.

    This is for small graphs, or for few `nodes`, as it searches from each.
    `approximate_harmonic_centrality` scores every node of a large graph.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - abs(G.matrix)` for correlations.

    Examples
    --------
    Who is closest to the others, by the number of mails? More mails mean closer, so a length is 1
    over their number. Read as lengths, the numbers would put Dan first, who has the fewest mails.
    Leave out pairs with 0 mails, as their length would be infinite:

    >>> import graphblas_algorithms as ga
    >>> one, other = ["ann", "bob", "ann", "bob", "cat"], ["bob", "cat", "dan", "dan", "dan"]
    >>> mails = ga.Graph.from_edges(one, other, [10, 5, 1, 1, 1])
    >>> lengths = mails.with_matrix(1 / mails.matrix)
    >>> closeness = mails.vector_to_dict(ga.closeness_centrality(lengths))
    >>> sorted(closeness, key=closeness.get, reverse=True)
    ['bob', 'ann', 'cat', 'dan']
    """
    G = as_graph(G, weighted=weighted)
    totals, reached = lengths_into(G, nodes)
    # NetworkX's `totsp > 0`: nothing reaches the node, or negative weights brought it below 0.
    result = ((reached - 1) / select.valuegt(totals, 0)).new(name="closeness_centrality")
    if wf_improved:
        result << result * ((reached - 1) / (len(G) - 1))
    return result


def lengths_into(G, nodes=None):
    """`(totals, reached)`: for each node, the sum of the lengths into it, and from how many nodes.

    A node is one of those that reach it. `nodes` is as for `closeness_centrality`; the others have
    no entry.
    """
    n = len(G)
    # Lengths in floats, as the score is: integer lengths, and their totals, can pass 2**63.
    if nodes is None and (weight := equal_weight(G)) is not None:
        hops, found = np.zeros(n), np.ones(n)
        for d, where, counts in hop_counts(G):
            hops[where] += d * counts
            found[where] += counts
        return Vector.from_dense(hops * weight), Vector.from_dense(found)
    totals = Vector(float, n, name="totals")
    reached = Vector(float, n, name="reached")
    if nodes is None:
        for _ids, D in distance_batches(G, dtype=float):
            # By column: the lengths into a node.
            totals(monoid.plus) << D.reduce_columnwise(monoid.plus)
            reached(monoid.plus) << D.reduce_columnwise(agg.count)
    else:
        # One walk from each node against the edges, rather than one from every node.
        for ids, D in distance_batches(reverse(G), G.list_to_ids(nodes), dtype=float):
            totals[ids] << D.reduce_rowwise(monoid.plus)
            reached[ids] << D.reduce_rowwise(agg.count)
    return totals, reached
