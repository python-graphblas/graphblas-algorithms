import numpy as np
from graphblas import Matrix, Vector, binary, monoid, unary
from graphblas.semiring import any_pair, plus_first

from ._helpers import as_graph, as_undirected_graph, offdiag_as_stored
from .centrality.harmonic import harmonic_centrality
from .exceptions import NoPath
from .shortest_paths.unweighted import bidirectional_shortest_path

__all__ = ["efficiency", "global_efficiency", "local_efficiency"]

# The masks of a chunk of `local_efficiency`'s walks hold up to this many (walk, node) pairs.
_PAIRS_PER_CHUNK = 2**24


def efficiency(G, u, v):
    """One over the fewest edges on a path from `u` to `v`, both labels; 0 if there is no path.

    Raises ZeroDivisionError if `u` and `v` are the same node.
    """
    G = as_graph(G)
    try:
        eff = 1 / (len(bidirectional_shortest_path(G, u, v)) - 1)
    except NoPath:
        eff = 0
    return eff


def global_efficiency(G, *, weighted=True):
    """The mean of `1 / d` over the lengths `d` between ordered pairs of distinct nodes.

    A pair with no path adds 0; the integer 0 for a graph of fewer than two nodes. In a directed
    graph a path follows the edges, so the two orders of a pair can have different lengths.

    This is for small graphs, as it searches from every node.

    The weights are lengths; `weighted=False` counts edges. If a greater weight means a closer link,
    pass `G.with_matrix(1 / G.matrix)`, or `1 - G.matrix` for correlations.
    """
    G = as_graph(G, weighted=weighted)
    n = len(G)
    if n < 2:
        return 0
    return harmonic_centrality(G).reduce(monoid.plus).get(0) / (n * (n - 1))


def local_efficiency(G):
    """The mean over the nodes of the global efficiency of the subgraph their neighbors induce.

    A node with a self-loop is its own neighbor, so it is in that subgraph, as NetworkX has it. The
    lengths count edges; weights are not used.
    """
    G = as_undirected_graph(G)
    n = len(G)
    A = G.get_property("A")
    owners, starts, _ = A.to_coo(values=False)
    sizes = unary.one[int](A).reduce_rowwise(monoid.plus).new().to_dense(fill_value=0)
    totals = np.zeros(n)
    # A walk from each neighbor of each node; its mask holds that node's neighbors.
    for lo, hi in _chunks(sizes[owners]):
        _add_inverse_lengths(totals, owners[lo:hi], starts[lo:hi], A, offdiag_as_stored(G))
    pairs = np.maximum(sizes * (sizes - 1), 1)  # a node of degree 0 or 1 adds 0
    return float((totals / pairs).sum()) / n


def _chunks(costs):
    """`(lo, hi)` ranges, one item at least, whose costs sum to `_PAIRS_PER_CHUNK` or less."""
    ends = np.cumsum(costs)
    lo = 0
    while lo < len(costs):
        base = ends[lo - 1] if lo else 0
        hi = max(lo + 1, int(np.searchsorted(ends, base + _PAIRS_PER_CHUNK, side="right")))
        yield lo, hi
        lo = hi


def _add_inverse_lengths(totals, owners, starts, A, offdiag):
    """Add to `totals[v]`, for the walks given, the sum of `1 / d` from each walk's start.

    Walk `i` starts at `starts[i]`, a neighbor of `owners[i]`, and may step only onto neighbors
    of its owner: it stays in the subgraph the owner's neighbors induce.
    """
    count, n = len(owners), A.nrows
    walks = np.arange(count, dtype=np.uint64)
    owner = Matrix.from_coo(walks, owners, True, nrows=count, ncols=n)
    unseen = any_pair[bool](owner @ A).new()
    frontier = Matrix.from_coo(walks, starts, True, nrows=count, ncols=n)
    unseen(~frontier.S, replace=True) << unseen
    sums = Vector(float, count)
    distance = 0
    while True:
        distance += 1
        # A dot product per mask entry: otherwise a step onto a hub would reach all of the hub's
        # neighbors, in every walk, before the mask cut it back.
        frontier = any_pair[bool](frontier @ offdiag).new(mask=unseen.S, axb_method="dot")
        if frontier.nvals == 0:
            break
        unseen(~frontier.S, replace=True) << unseen
        reached = unary.one[float](frontier).reduce_rowwise(monoid.plus).new()
        sums(binary.plus) << reached * (1 / distance)
    totals += plus_first[float](sums @ owner).new().to_dense(fill_value=0.0)
