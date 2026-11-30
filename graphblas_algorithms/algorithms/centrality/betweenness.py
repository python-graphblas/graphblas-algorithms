"""Brandes' betweenness centrality over a batch of sources at a time.

After LAGraph's LAGr_Betweenness (Kolodziej and Davis): row `i` of every matrix belongs to the
batch's `i`-th source, so each level of the walk is one matrix multiply for the whole batch.
"""

import numpy as np
from graphblas import Matrix, Vector, binary, monoid, unary
from graphblas.semiring import plus_first

__all__ = ["betweenness_centrality"]

# A batch holds up to `len(batch) * n` (source, node) pairs, at the walk's peak about 64 bytes a
# pair, so the default batch keeps a call near 256 MiB.
_BATCH_BUDGET = 256 * 1024**2
_BYTES_PER_PAIR = 64


def betweenness_centrality(G, sources=None, *, endpoints=False, chunksize=None):
    """Unnormalized, unweighted betweenness over the ordered pairs of sources and targets.

    For each node `v`, the sum over sources `s` and targets `t` of the fraction of shortest
    `s`-`t` paths that pass through `v`. `sources` is a list of node keys, or None for every
    node. `chunksize` is the number of sources per batch, None for a batch of about 256 MiB: a
    wider batch makes fewer, larger multiplies and holds more memory.
    """
    A = G.get_property("offdiag")
    # A self-loop in `AT` is harmless: each step back down keeps only the level above.
    AT = G.get_property("AT") if G.is_directed() else A
    n = A.nrows
    ids = np.arange(n, dtype=np.uint64) if sources is None else G.list_to_ids(sources)
    if chunksize is None:
        chunksize = _BATCH_BUDGET // (_BYTES_PER_PAIR * max(n, 1))
    size = max(1, chunksize)
    result = Vector(float, n, name="betweenness_centrality")
    for start in range(0, len(ids), size):
        batch = ids[start : start + size]
        sigma, levels = _forward(A, batch)
        _add_dependencies(result, sigma, levels, AT)
        if endpoints:
            # A reached node is the endpoint of the paths to it...
            reached = unary.one[float](sigma).new()
            result(binary.plus) << reached.reduce_columnwise(monoid.plus)
            # ...and each source of its paths to the others it reaches, `counts - 1`, less the
            # 1 it just got for reaching itself.
            counts = reached.reduce_rowwise(monoid.plus).new()
            result(binary.plus)[batch] << counts - 2
    return result


def _forward(A, batch):
    """The shortest-path counts from each source, all of them and per level below the sources."""
    rows = np.arange(len(batch), dtype=np.uint64)
    # Floats, as NetworkX counts: on a 40 x 40 grid the counts pass 2**63.
    level = Matrix.from_coo(rows, batch, 1.0, float, nrows=len(batch), ncols=A.ncols)
    sigma = level.dup(name="sigma")
    # Sparse while few pairs are reached, so memory follows the reach; a bitmap from a hundredth
    # of the batch on, so adding a level in and masking the next multiply cost the level, not sigma.
    sigma.ss.config["bitmap_switch"] = 0.01
    levels = []
    while True:
        level = plus_first[float](level @ A).new(mask=~sigma.S)
        if level.nvals == 0:
            return sigma, levels
        levels.append(level)
        sigma(binary.plus) << level


def _add_dependencies(result, sigma, levels, AT):
    """Add each node's dependencies, `delta[s, v]`, summed over the batch's sources `s`.

    `delta[s, v]` is `sigma[s, v]` times the sum, over the successors `w` of `v` on the level
    below, of `(1 + delta[s, w]) / sigma[s, w]`. So `Q = delta / sigma` is, at `v`, the sum over
    those `w` of `1 / sigma[s, w] + Q[s, w]`: each level back up is one multiply, and `sigma` is
    multiplied back in once, at the end. A node is on one level per source, so its `Q` is found
    once, from the level below.
    """
    # Zero on every reached pair, so `inverse & Q` covers a whole level and a sink's `delta` is
    # exactly 0.
    Q = binary.second(sigma, 0.0).new()
    inverse = unary.minv(sigma).new()
    for d in range(len(levels) - 1, 0, -1):
        W = binary.plus(inverse & Q).new(mask=levels[d].S)  # `(1 + delta) / sigma` on level d
        Q(binary.plus) << plus_first[float](W @ AT).new(mask=levels[d - 1].S)
    Q(binary.times) << sigma
    result(binary.plus) << Q.reduce_columnwise(monoid.plus)
