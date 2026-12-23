import graphblas as gb
import numpy as np
from graphblas import Matrix

from .._bfs import walk
from .._helpers import as_labels
from ..components._labels import largest_piece
from ..exceptions import PointlessConcept
from .weighted import _length_dtype, bellman_ford_path_lengths, without_nan

# A batch holds a length for every pair it reaches, for each source at most the nodes of the
# largest component. Memory is about 64 bytes a pair at a breadth-first batch's peak.
_BATCH_BUDGET = 1024**3
_BYTES_PER_PAIR = 64
# To look for the part of a graph that the paths are in takes the time of a search or two. It is
# not done for fewer sources, or where so many steps lead to half of the graph or more.
_MANY_SOURCES = 8
_FEW_STEPS = 20


def _batch_size(reached):
    return max(1, _BATCH_BUDGET // (_BYTES_PER_PAIR * max(reached, 1)))


def distance_batches(G, sources=None, *, cutoff=None, dtype=None):
    """Yield `(ids, D)` per batch of `sources`: `D[i, j]` is the length from `ids[i]` to `j`.

    `sources` is a list of labels or a Vector, by default all nodes. A length is the least sum of
    `G`'s values along a path, a hop count on an unweighted graph. A pair with no path has no entry,
    and a source's length to itself is a stored 0. `cutoff` and `dtype` are as
    `bellman_ford_path_lengths` takes them.
    """
    sources = list(G) if sources is None else as_labels(G, sources)
    size = _batch_size(len(G))
    if size < len(sources):  # finding the components takes longer than a search or two
        size = _batch_size(largest_piece(G))
    for start in range(0, len(sources), size):
        batch = sources[start : start + size]
        yield G.list_to_ids(batch), bellman_ford_path_lengths(G, batch, cutoff=cutoff, dtype=dtype)


def lengths_between(G, sources, targets, *, cutoff=None, dtype=None):
    """What `shortest_path_lengths` returns for `targets`, by the values of `G`."""
    G = without_nan(G)
    src = np.arange(len(G)) if sources is None else G.list_to_ids(sources)
    dst = G.list_to_ids(targets)
    dtype = _length_dtype(G, G.get_property("offdiag"), dtype)  # a part may have no edges
    # With negative weights, a search tells if its sources reach a negative cycle: keep to those
    turned = len(dst) < len(src) and not G.get_property("has_negative_edges+")
    if turned:
        G, src, dst = reverse(G), dst, src
    if len(src) == 0:
        D = Matrix(dtype, 0, len(dst))
    else:
        if cutoff is None:  # which keeps every search to a part already
            G, src, dst = _part_between(G, src, dst)
        batches = distance_batches(G, G.list_to_keys(src.tolist()), cutoff=cutoff, dtype=dtype)
        D = gb.ss.concat([[D[:, dst].new()] for _, D in batches])
    return D.T.new() if turned else D


def _part_between(G, src, dst):
    """`(H, src, dst)`, where `H` is a part of `G` with every shortest path from `src` to `dst`.

    Take the trip from one node to v and back. If v is on a shortest path from s to t, its trip is
    no longer than those of s and t together, as that path is no longer than the way from s to t by
    that node. So nodes with a longer trip can be left out.
    """
    whole = G, src, dst
    if len(src) < _MANY_SOURCES or G.get_property("has_negative_edges+"):
        return whole
    if G.get_property("max_element+").get(0) == np.inf:
        return whole  # a length of inf is not less than any other
    if 2 * walk(G, src[:1], max_level=_FEW_STEPS)[0].nvals > len(G):
        return whole
    first = G.list_to_keys(src[:1])
    trip = bellman_ford_path_lengths(G, first, dtype=float).to_dense(np.inf)[0]
    if G.is_directed():
        back = bellman_ford_path_lengths(reverse(G), first, dtype=float)
        trip += back.to_dense(np.inf)[0]
    else:
        trip *= 2
    known = trip < np.inf
    ends = [trip[ids[known[ids]]] for ids in (src, dst)]
    keep = trip <= sum(end.max(initial=0) for end in ends) * (1 + 1e-9)
    if not G.is_directed():
        keep |= ~known  # other components, with paths of their own
    elif sum(map(len, ends)) < len(src) + len(dst):
        return whole
    ids = np.flatnonzero(keep)
    if 2 * len(ids) > len(G):
        return whole
    return G._of(G._A[ids, ids].new(), G._weight), *(np.searchsorted(ids, x) for x in (src, dst))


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
        rv._cache["AT"] = G.get_property("A")
        return rv

    return G._cacheit("reverse", compute)
