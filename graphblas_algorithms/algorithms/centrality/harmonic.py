import numpy as np
from graphblas import Vector, monoid, select, unary
from graphblas.semiring import plus_first

from ..shortest_paths._distance_batches import distance_batches, reverse
from ..shortest_paths._hop_counts import equal_weight, hop_counts

__all__ = ["harmonic_centrality"]


def harmonic_centrality(G, nbunch=None, sources=None):
    """The sum of `1 / d(v, u)` over the sources `v`, for each node `u` of `nbunch`.

    `nbunch` and `sources` are lists of distinct node keys, or None for every node. A length
    of 0 adds nothing. The result has an entry for each node of `nbunch` that some source
    reaches at a nonzero length; other entries may be present for nodes outside `nbunch`.
    """
    n = len(G)
    result = Vector(float, n, name="harmonic_centrality")
    # Lengths in floats, as the answer is: integer ones could pass 2**63.
    if nbunch is not None and len(nbunch) < (n if sources is None else len(sources)):
        # Fewer targets than sources: walk from each target against the edges, as NetworkX does.
        among = None if sources is None else G.set_to_vector(sources)
        for ids, D in distance_batches(reverse(G), nbunch, dtype=float):
            R = unary.minv[float](select.valuene(D, 0)).new()
            if among is None:
                result[ids] << R.reduce_rowwise(monoid.plus)
            else:
                result[ids] << plus_first(R @ among)
    elif (weight := equal_weight(G)) is not None:
        sums = np.zeros(n)
        ids = None if sources is None else G.list_to_ids(sources)
        for d, where, counts in hop_counts(G, ids):
            sums[where] += counts / (d * float(weight))
        result << select.valuene(Vector.from_dense(sums), 0)
    else:
        for _ids, D in distance_batches(G, sources, dtype=float):
            R = unary.minv[float](select.valuene(D, 0)).new()
            # By column: the sum is over the paths into a node.
            result(monoid.plus) << R.reduce_columnwise(monoid.plus)
    return result
