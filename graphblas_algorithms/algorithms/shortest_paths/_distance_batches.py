import numpy as np

from .weighted import bellman_ford_path_lengths

# A batch holds a length for every pair it reaches, up to `len(batch) * n` of them, so the
# batch size is what bounds memory: about 64 bytes a pair at a breadth-first batch's peak.
_BATCH_BUDGET = 1024**3
_BYTES_PER_PAIR = 64


def _batch_size(n):
    return max(1, _BATCH_BUDGET // (_BYTES_PER_PAIR * n))


def distance_batches(G, sources=None, *, dtype=None):
    """Yield `(ids, D)` per batch of `sources`: `D[i, j]` is the length from `ids[i]` to `j`.

    `sources` is a list of node keys, or None for every node. A length is the least sum of
    `G`'s values along a path, a hop count on an unweighted graph. A pair with no path has no
    entry, and a source's length to itself is a stored 0. `dtype` is the lengths' dtype, as
    `bellman_ford_path_lengths` takes it.
    """
    n = len(G)
    if n == 0:
        return
    size = _batch_size(n)
    if sources is None:
        if size >= n:
            yield np.arange(n, dtype=np.uint64), bellman_ford_path_lengths(G, dtype=dtype)
            return
        sources = list(G)
    for start in range(0, len(sources), size):
        batch = sources[start : start + size]
        yield G.list_to_ids(batch), bellman_ford_path_lengths(G, batch, dtype=dtype)


def reverse(G):
    """`G` with every edge turned round, over its cached transpose; an undirected `G` itself."""
    if not G.is_directed():
        return G
    return G._cacheit(
        "reverse", lambda: type(G)(G.get_property("AT"), key_to_id=G._key_to_id, weight=G._weight)
    )
