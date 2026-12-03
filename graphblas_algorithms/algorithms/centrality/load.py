"""Load centrality over a batch of sources at a time, as NetworkX's load_centrality computes it.

Load is betweenness with each unit a node passes up split equally among its predecessors, the
nodes a level above with an edge to it, rather than by their counts of shortest paths. The walk
is betweenness's, a row per source, with each level holding its nodes' predecessor counts.
"""

from graphblas import Matrix, Vector, binary, monoid, unary
from graphblas.semiring import plus_first, plus_pair

from .betweenness import (
    _BYTES_PER_PAIR,
    _EDGE_BYTES_PER_PAIR,
    _add_edge_credit,
    _batches,
    _sources,
    _walk_matrices,
)

__all__ = ["edge_load_centrality", "load_centrality"]


def load_centrality(G, *, levels=None, chunksize=None):
    """Unnormalized load of each node, summed over every source.

    From a source `s`, a node `v` on level `d` passes `1 + L(v)` up, split equally among its
    predecessors, where `L(v)` is what `v` got from below; a node on level 1 passes nothing, as
    its one predecessor is `s`. `levels` is the most levels walked below each source, None for
    all. `chunksize` is the number of sources per batch, None for a batch of about 256 MiB.
    """
    A, AT = _walk_matrices(G)
    result = Vector(float, A.nrows, name="load_centrality")
    for batch in _batches(G, None, chunksize, _BYTES_PER_PAIR):
        below = _forward(A, batch, levels)
        L = None
        for d in range(len(below) - 1, 0, -1):
            passed = unary.one[float](below[d]).new()
            if L is not None:
                passed(binary.plus) << L
            share = binary.truediv(passed & below[d]).new()
            L = plus_first[float](share @ AT).new(mask=below[d - 1].S)
            result(binary.plus) << L.reduce_columnwise(monoid.plus)
    return result


def edge_load_centrality(G, *, levels=None, chunksize=None):
    """Load of each ordered pair of nodes an edge joins, either way, summed over every source.

    From a source, an edge from a node to one of its successors a level below carries
    `g(w) = 1 + U(w) / p(w)` at its lower end `w`, where `p(w)` counts `w`'s predecessors and
    `U(w)` sums `g` over the edges below `w`; every other edge carries 1. A pair `(u, v)` with
    an edge either way gets what both edges carry, so the Matrix is symmetric, a self-loop at
    the number of nodes. `levels` and `chunksize` are as for `load_centrality`.
    """
    A, AT = _walk_matrices(G)
    n = A.nrows
    credit = Matrix(float, n, n, name="edge_load_credit")
    for batch in _batches(G, None, chunksize, _EDGE_BYTES_PER_PAIR):
        below = _forward(A, batch, levels)
        # `g(w) - 1` by level, the credit of each edge into a node on that level.
        Y = [None] * len(below)
        U = None
        for d in range(len(below) - 1, -1, -1):
            g = unary.one[float](below[d]).new()
            if U is None:
                Y[d] = Matrix(float, *below[d].shape)
            else:
                Y[d] = binary.truediv(U & below[d]).new()
                g(binary.plus) << Y[d]
            if d > 0:
                U = plus_first[float](g @ AT).new(mask=below[d - 1].S)
        above = [_sources(batch, n), *(unary.one[float](level).new() for level in below[:-1])]
        _add_edge_credit(credit, A, above, Y)
    pairs = G._A.dup(float, name="edge_load_centrality")
    pairs << binary.any(pairs | pairs.T)
    pairs(pairs.S) << float(n)
    pairs(binary.plus) << credit
    pairs(binary.plus) << credit.T
    return pairs


def _forward(A, batch, levels):
    """Each level below the sources, at most `levels`, with each node's count of predecessors."""
    level = _sources(batch, A.ncols)
    seen = level.dup(name="seen")
    seen.ss.config["bitmap_switch"] = 0.01  # as betweenness's `sigma`
    below = []
    while levels is None or len(below) < levels:
        level = plus_pair[float](level @ A).new(mask=~seen.S)
        if level.nvals == 0:
            break
        below.append(level)
        seen(binary.plus) << level
    return below
