from .._bfs import walk
from .._helpers import as_labels
from ..components._labels import largest_piece
from ..exceptions import PointlessConcept
from .weighted import bellman_ford_path_lengths, without_nan

# A batch holds a length for every pair it reaches, for each source at most the nodes of the
# largest component. Memory is about 64 bytes a pair at a breadth-first batch's peak.
_BATCH_BUDGET = 1024**3
_BYTES_PER_PAIR = 64


def _batch_size(reached):
    return max(1, _BATCH_BUDGET // (_BYTES_PER_PAIR * max(reached, 1)))


def distance_batches(G, sources=None, *, dtype=None):
    """Yield `(ids, D)` per batch of `sources`: `D[i, j]` is the length from `ids[i]` to `j`.

    `sources` is a list of node keys, or None for every node. A length is the least sum of
    `G`'s values along a path, a hop count on an unweighted graph. A pair with no path has no
    entry, and a source's length to itself is a stored 0. `dtype` is the lengths' dtype, as
    `bellman_ford_path_lengths` takes it.
    """
    sources = list(G) if sources is None else as_labels(G, sources)
    size = _batch_size(len(G))
    if size < len(sources):  # finding the components takes longer than a search or two
        size = _batch_size(largest_piece(G))
    for start in range(0, len(sources), size):
        batch = sources[start : start + size]
        yield G.list_to_ids(batch), bellman_ford_path_lengths(G, batch, dtype=dtype)


def every_pair_has_a_length(G):
    """Whether every node reaches every node: one reaches all, and all reach it."""
    n = len(G)
    if n == 0:
        raise PointlessConcept("Connectivity is undefined for the null graph.")
    G = without_nan(G)  # no path takes an edge of NaN
    directions = ("out", "in") if G.is_directed() else ("out",)
    return all(walk(G, [0], direction=direction)[0].nvals == n for direction in directions)


def reverse(G):
    """`G` with every edge turned round, over its cached transpose; an undirected `G` itself."""
    if not G.is_directed():
        return G

    def compute():
        rv = G._of(G.get_property("AT"), G._weight, G._key_to_id)
        rv._cache["AT"] = G._A
        return rv

    return G._cacheit("reverse", compute)
