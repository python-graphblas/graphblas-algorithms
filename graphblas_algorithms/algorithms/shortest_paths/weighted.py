from heapq import heappop, heappush
from itertools import pairwise, repeat

import graphblas as gb
import numpy as np
import scipy as sp
from graphblas import Matrix, Vector, binary, dtypes, monoid, replace, select, unary
from graphblas.semiring import any_pair, min_plus

from .._bfs import walk, walk_each
from .._helpers import checked_sum_type
from ..components._labels import component_numbers, strong_component_labels, weak_labels
from ..exceptions import NoPath, Unbounded
from ._hop_counts import equal_weight
from ._parents import find_parents, in_tree_order
from .unweighted import (
    bidirectional_shortest_path,
    by_nearest,
    follow,
    paths_in_trees,
    predecessor,
)

__all__ = [
    "all_pairs_lengths_and_paths",
    "bellman_ford_path",
    "bellman_ford_path_length",
    "bellman_ford_path_lengths",
    "length_and_path",
    "lengths_and_paths",
    "multi_source_bellman_ford_path_length",
    "negative_edge_cycle",
    "predecessor_and_length",
    "single_source_bellman_ford_path_length",
]


# A round of Bellman-Ford costs its calls to GraphBLAS however few nodes it changes. A search that
# is not done after this many follows long paths, as on a road network, and SciPy's Dijkstra
# finds those much sooner.
_MOST_ROUNDS = 32
# How many lengths Dijkstra finds at a time: 32 MiB, as it gives one for every node, reached or not
_MOST_LENGTHS = 2**22
# SciPy copies and searches the whole graph even if the target is near, so Python searches first.
# It looks at these edges and one more for so many nodes and edges, about a tenth of SciPy's time.
_FIRST_EDGES = 64
_EDGES_FOR_AN_EDGE = 256
_LEAST_NODES = 256  # that Dijkstra searches at a time: many components at once if they are small


def _length_dtype(G, A, dtype=None):
    """`dtype`, or else the lengths' dtype over `A`, which is `G` without self-loops.

    A graph with no edge between two nodes has only zero lengths, NetworkX's integer 0. Other
    lengths are added as `checked_sum_type` says, which raises OverflowError where integer ones
    could reach 2**63.
    """
    if dtype is not None:
        return dtype
    return int if A.nvals == 0 else checked_sum_type(G, "path")


def without_nan(G):
    """`G`, or a copy without the edges whose weight is NaN: no path is shorter for taking one."""
    return _keep_edges(G, "without_nan", select.valuele)


def without_nan_and_inf(G):
    """`G`, or a copy without the edges whose weight is NaN or inf.

    With them gone, a node that only an infinite path reaches counts as not reached.
    """
    return _keep_edges(G, "without_nan_and_inf", select.valuelt)


def _keep_edges(G, name, compare):
    if G._A.dtype.np_type.kind != "f":
        return G

    def compute():
        A = compare(G._A, np.inf).new()  # false for NaN, whichever way it compares
        if A.nvals == G._A.nvals:
            return None
        return G._of(A, G._weight, G._key_to_id)

    H = G._cacheit(name, compute)
    return G if H is None else H


def _most_edges(cutoff, weight, n):
    """The most edges of `weight` that a path no longer than `cutoff` has; None for no limit."""
    if cutoff is None:
        return None
    if cutoff < weight:
        return 0
    # Added one by one, as a search adds them: 0.1 six times is 0.6, and 6 * 0.1 is more.
    lengths = np.cumsum(np.full(int(min(cutoff // weight + 1, n)), weight))
    return int(np.searchsorted(lengths, cutoff, side="right"))


def _suits_dijkstra(G):
    """Whether SciPy's Dijkstra finds the lengths in `G`, which has no weight of NaN."""
    A = G._A
    if G.get_property("has_negative_edges+") or A.nvals >= 2**31:
        return False
    # It adds in FP64, which is exact for integers below 2**53, and has inf for "not reached".
    limit = np.inf if A.dtype.np_type.kind == "f" else 2**53
    return A.nrows * G.get_property("max_element+").get(0) < limit


def _is_long(rounds, changed, found):
    """Whether to leave a search to SciPy's Dijkstra, which has to begin again.

    Not if the last round changed few of the lengths found so far, as the search is then most often
    all but done: at round 32, mostly under 3% on a web graph, and 8% or more on a grid. A path can
    look the same for ever, so there is an end to it.
    """
    if rounds < _MOST_ROUNDS:
        return False
    return changed.nvals > 0.03 * found.nvals or rounds >= 2 * _MOST_ROUNDS


def _to_scipy(G):
    n = G._A.nrows
    indptr, indices, weights = G._A.to_csr()
    return sp.sparse.csr_array(
        (weights.astype(float), indices.astype(np.int32), indptr.astype(np.int32)), shape=(n, n)
    )


def _dijkstra(A, src_ids, cutoff=None, **options):
    """SciPy's lengths over `A` from each of `src_ids` to every node, inf if not reached."""
    return sp.sparse.csgraph.dijkstra(
        A,
        indices=src_ids.astype(np.int32),
        limit=np.inf if cutoff is None else cutoff,
        **options,
    )


def _dijkstra_each(G, src_ids, cutoff, dtype, name):
    """The lengths from each of `src_ids`, a row for each. A node not reached has no entry."""
    n = len(G)
    tiles, order = [], []
    for rows, nodes, lengths in _dijkstra_by_part(G, src_ids, cutoff):
        tile = select.valuelt(Matrix.from_dense(lengths), np.inf).new(dtype)
        if len(nodes) < n:
            row, col, values = tile.to_coo()
            tile = Matrix.from_coo(row, nodes[col], values, nrows=len(rows), ncols=n)
        tiles.append([tile])
        order.append(rows)
    D = gb.ss.concat(tiles, name=name)
    order = np.concatenate(order)
    if (order[1:] < order[:-1]).any():
        D = D[np.argsort(order), :].new(name=name)
    return D


def _dijkstra_by_part(G, src_ids, cutoff, **options):
    """Yield `(rows, nodes, found)`, where `found` is what `_dijkstra` returns for a part of `G`.

    Its rows are for the sources `src_ids[rows]`, and its columns for the ids `nodes`, in order.
    SciPy gives each source a value for every node, reached or not. In a graph of many small
    components that would take longer than the search, so each search is over a part that has no
    edge to the others: a component, or some that together have few nodes.
    """
    A = _to_scipy(G)
    component, _ = component_numbers(weak_labels(G))
    sizes = np.bincount(component)
    windows, part = np.unique((np.cumsum(sizes) - sizes) // _LEAST_NODES, return_inverse=True)
    part = part[component]
    has_source = np.zeros(len(windows), bool)
    has_source[part[src_ids]] = True
    nodes = np.flatnonzero(has_source[part])
    nodes = nodes[np.argsort(part[nodes], kind="stable")]
    rows = np.argsort(part[src_ids], kind="stable")
    if len(windows) > 1:
        A = A[nodes][:, nodes]
    place = np.empty(len(part), np.int64)
    place[nodes] = np.arange(len(nodes))
    ends = np.arange(len(windows) + 1)
    node_ends = np.searchsorted(part[nodes], ends).tolist()
    row_ends = np.searchsorted(part[src_ids[rows]], ends).tolist()
    for (i, j), (start, stop) in zip(pairwise(node_ends), pairwise(row_ends), strict=True):
        if start == stop:
            continue
        A_part = A[i:j, i:j]
        size = max(1, _MOST_LENGTHS // (j - i))
        for first in range(start, stop, size):
            batch = rows[first : min(first + size, stop)]
            yield batch, nodes[i:j], _dijkstra(A_part, place[src_ids[batch]] - i, cutoff, **options)


def _tails_of_minus_inf(G):
    """The tails of the edges of -inf that are on a cycle, which no search finds to be negative.

    A length of -inf gets no shorter. A cycle that has an edge of inf too adds up to nothing.
    """

    def compute():
        A = G.get_property("offdiag")
        if A.dtype.np_type.kind != "f" or G.get_property("min_element-").get() != -np.inf:
            return np.empty(0, np.uint64)
        tails, heads, _ = select.valueeq(A, -np.inf).new().to_coo(values=False)
        labels = strong_component_labels(select.valuelt(A, np.inf).new())
        return tails[labels[tails] == labels[heads]]

    return G._cacheit("tails_of_minus_inf", compute)


def _bellman_ford_path_length(G, sources, target=None, *, cutoff=None, name):
    """Lengths from the nearest of `sources`; with `target`, only its own is sure to be least."""
    # No need for `is_weighted=` keyword, b/c this is assumed to be weighted (I think)
    G = without_nan(G)
    if cutoff is not None and not cutoff < np.inf:
        cutoff = None  # inf, or NaN, which no length is greater than
    src_ids = np.unique(G.list_to_ids(sources))
    dst_id = None if target is None else G._key_to_id[target]

    if (weight := equal_weight(G)) is not None:
        dtype = _length_dtype(G, G.get_property("offdiag"))
        d, _ = walk(G, src_ids, target=dst_id, max_level=_most_edges(cutoff, weight, len(G)))
        d = d.dup(dtype, name=name)
        if weight != 1:
            d *= weight
        return d
    if (
        G.get_property("is_iso")
        and G.get_property("has_negative_edges+")
        and not G.is_directed()
        and G._A[src_ids, :].nvals > 0
    ):
        # For undirected graphs, any negative edge is a cycle
        raise Unbounded("Negative cycle detected.")

    # Use `offdiag` instead of `A`, b/c self-loops don't contribute to the result,
    # and negative self-loops are easy negative cycles to avoid.
    # We check if we hit a self-loop negative cycle at the end.
    A, is_negative, has_negative_diagonal = G.get_properties(
        "offdiag has_negative_edges- has_negative_diagonal"
    )
    # A path may pass `cutoff` and come back under it by a negative edge: then drop at the end.
    final_cutoff, cutoff = (cutoff, None) if is_negative else (None, cutoff)
    dtype = _length_dtype(G, A)
    n = A.nrows
    d = Vector.from_coo(src_ids, 0, dtype, size=n, name=name)
    cur = d.dup(name="cur")
    mask = Vector(bool, n, name="mask")
    one = unary.one[bool]
    for i in range(n - 1):
        if _is_long(i, cur, d) and _suits_dijkstra(G):
            lengths = _dijkstra(_to_scipy(G), src_ids, cutoff, min_only=True)
            ids = np.flatnonzero(lengths < np.inf)
            return Vector.from_coo(ids, lengths[ids], dtype, size=n, name=name)
        # This is a slightly modified Bellman-Ford algorithm.
        # `cur` is the current frontier of values that improved in the previous iteration.
        # This means that in this iteration we drop values from `cur` that are not better.
        cur << min_plus[dtype](cur @ A)
        if cutoff is not None:
            cur << select.valuele(cur, cutoff)

        # Mask is True where cur not in d or cur < d
        mask << one(cur)
        mask(binary.second) << binary.lt(cur & d)

        # Drop values from `cur` that didn't improve
        cur(mask.V, replace) << cur
        if cur.nvals == 0:
            break
        # Update `d` with values that improved
        d(cur.S) << cur
        if dst_id is not None and not is_negative and not has_negative_diagonal:
            # Limit exploration if we have a target; with negative values, NetworkX raises for
            # any negative cycle the walk reaches, so the walk goes everywhere.
            cutoff = cur.get(dst_id, cutoff)
    else:
        # Check for negative cycle when for loop completes without breaking
        cur << min_plus[dtype](cur @ A)
        if cutoff is not None:
            cur << select.valuele(cur, cutoff)
        mask << binary.lt(cur & d)
        if mask.reduce(monoid.lor).get(False):
            raise Unbounded("Negative cycle detected.")
    if has_negative_diagonal:
        # We removed diagonal entries above, so check if we visited one with a negative weight
        diag = G.get_property("diag")
        cur << select.valuelt(diag, 0)
        if any_pair(d @ cur):
            raise Unbounded("Negative cycle detected.")
    ends = _tails_of_minus_inf(G)
    if len(ends) and select.valuelt(d[ends].new(), np.inf).new().nvals:
        raise Unbounded("Negative cycle detected.")
    if final_cutoff is not None:
        within = select.valuele(d, final_cutoff).new(name=name)
        within(binary.first)[src_ids] << d[src_ids]  # a source is always within
        d = within
    return d


def single_source_bellman_ford_path_length(
    G, source, *, cutoff=None, name="single_source_bellman_ford_path_length"
):
    """The least total weight of a path from the node labeled `source` to each node.

    A Vector, FP64 or, if the weights are integers, INT64. A node has no entry if it is not
    reached, or is farther than `cutoff`. Weights may be negative, but if a cycle that `source`
    reaches adds up to less than 0 there is no least, and this raises Unbounded. A negative edge of
    an undirected graph is such a cycle. Edges with a weight of NaN are not used. Raises
    OverflowError if integer weights are so large that a length could reach 2**63.
    """
    return _bellman_ford_path_length(G, [source], cutoff=cutoff, name=name)


def bellman_ford_path_length(G, source, target):
    """The least total weight of a path from `source` to `target`, both labels, as a number.

    Raises NoPath if there is no path. What `single_source_bellman_ford_path_length` says of
    negative, NaN and large weights holds here too.
    """
    d = _bellman_ford_path_length(G, [source], target, name="bellman_ford_path_length")
    length = d.get(G._key_to_id[target])
    if length is None:
        raise NoPath(f"node {target} not reachable from {source}")
    return length


def multi_source_bellman_ford_path_length(G, sources, *, cutoff=None):
    """The length of a shortest path to each node from whichever of `sources` is nearest.

    A Vector with no entry for a node that is not reached, or is farther than `cutoff`.
    """
    return _bellman_ford_path_length(G, sources, cutoff=cutoff, name="multi_source_path_length")


def bellman_ford_path_lengths(G, nodes=None, *, dtype=None, cutoff=None):
    """The least total weight of a path from each node, or each of `nodes`, to every node.

    A Matrix with a row for each start and a column for each end, as for
    `all_pairs_shortest_path_length`. What `single_source_bellman_ford_path_length` says of
    negative, NaN and large weights holds here too.

    Parameters
    ----------
    nodes : list, optional
        The labels of the nodes to start from, by default all.
    dtype : dtype, optional
        The type to add in, and to compare with `cutoff`; by default FP64, or INT64 if the
        weights are integers. A floating-point type never raises OverflowError.
    cutoff : number, optional
        Leave out the lengths greater than this. A node's length to itself is always there.
    """
    # Same algorithms as in `single_source_bellman_ford_path_length`, but with
    # `Cur` as a Matrix with each row corresponding to a source node.
    G = without_nan(G)
    if cutoff is not None and not cutoff < np.inf:
        cutoff = None
    if (weight := equal_weight(G)) is not None:
        ids = G.list_to_ids(nodes)
        dtype = _length_dtype(G, G.get_property("offdiag"), dtype)
        D, _ = walk_each(G, ids, max_level=_most_edges(cutoff, weight, len(G)), dtype=dtype)
        if weight != 1:
            D *= weight
        return D
    if G.get_property("is_iso") and G.get_property("has_negative_edges+") and not G.is_directed():
        # For undirected graphs, any negative edge is a cycle
        if nodes is not None:
            ids = G.list_to_ids(nodes)
            if G._A[ids, :].nvals > 0:
                raise Unbounded("Negative cycle detected.")
        elif G._A.nvals > 0:
            raise Unbounded("Negative cycle detected.")

    A, has_negative_diagonal = G.get_properties("offdiag has_negative_diagonal")
    dtype = _length_dtype(G, A, dtype)
    n = A.nrows
    if nodes is None:
        ids = np.arange(n)
        # TODO: `D = Vector.from_scalar(0, n, dtype).diag()`
        D = Vector(dtype, n, name="bellman_ford_path_lengths_vector")
        D << 0
        D = D.diag(name="bellman_ford_path_lengths")
    else:
        ids = G.list_to_ids(nodes)
        D = Matrix.from_coo(
            np.arange(len(ids), dtype=np.uint64),
            ids,
            0,
            dtype,
            nrows=len(ids),
            ncols=n,
            name="bellman_ford_path_lengths",
        )
    Cur = D.dup(name="Cur")
    Mask = Matrix(bool, D.nrows, D.ncols, name="Mask")
    one = unary.one[bool]
    # A walk back to its source that improves on 0 is a negative cycle. Looking there finds a
    # cycle through a source in as many steps as it has edges, instead of n.
    Sources = one(D).new(name="Sources") if G.get_property("has_negative_edges-") else None
    # Dijkstra adds the weights in FP64, which gives the same sums to the last bit in these types.
    is_float = A.dtype.np_type.kind == "f"
    is_exact = D.dtype == "FP64" or (D.dtype == "INT64" and not is_float)
    for i in range(n - 1):
        if _is_long(i, Cur, D) and is_exact and _suits_dijkstra(G):
            D = _dijkstra_each(G, ids, cutoff, dtype, D.name)
            break
        Cur << min_plus[dtype](Cur @ A)
        if cutoff is not None and Sources is None:
            Cur << select.valuele(Cur, cutoff)
        Mask << one(Cur)
        Mask(binary.second) << binary.lt(Cur & D)
        Cur(Mask.V, replace) << Cur
        if Cur.nvals == 0:
            break
        if Sources is not None and binary.pair(Cur & Sources).new().nvals > 0:
            raise Unbounded("Negative cycle detected.")
        D(Cur.S) << Cur
    else:
        Cur << min_plus[dtype](Cur @ A)
        if cutoff is not None and Sources is None:
            Cur << select.valuele(Cur, cutoff)
        Mask << binary.lt(Cur & D)
        if Mask.reduce_scalar(monoid.lor):
            raise Unbounded("Negative cycle detected.")
    if has_negative_diagonal:
        diag = G.get_property("diag")
        cur = select.valuelt(diag, 0)
        if any_pair(D @ cur).nvals > 0:
            raise Unbounded("Negative cycle detected.")
    ends = _tails_of_minus_inf(G)
    if len(ends) and select.valuelt(D[:, ends].new(), np.inf).new().nvals:
        raise Unbounded("Negative cycle detected.")
    if cutoff is not None and Sources is not None:
        # As in `_bellman_ford_path_length`, not before the end with a negative edge
        Within = select.valuele(D, cutoff).new(name=D.name)
        Within(Sources.S, binary.first) << D
        D = Within
    return D


def lengths_and_paths(G, sources, *, cutoff=None):
    """`(lengths, paths)` from the nearest of `sources`: a Vector, and a dict of lists of nodes.

    They are for each node that a path no longer than `cutoff` reaches, and for the sources.
    """
    G = without_nan(G)
    src_ids = np.unique(G.list_to_ids(sources))
    lengths, parents = _search(G, src_ids, cutoff)
    ids, paths = _paths_from(G.keys_by_id(), src_ids, lengths, parents, cutoff)
    return Vector.from_coo(ids, lengths[ids], size=len(G), name="lengths"), paths


def all_pairs_lengths_and_paths(G, *, cutoff=None):
    """Yield `(node, lengths_and_paths(G, [node], cutoff=cutoff))` for each node.

    The nodes come in their order in a connected graph, and else may come by component.
    """
    G = without_nan(G)
    n = len(G)
    keys, names = list(G), G.keys_by_id()
    src_ids = np.fromiter(G._key_to_id.values(), np.int64, n)
    H, heights, limit = G, None, _limit(cutoff)
    if G.get_property("has_negative_edges-"):
        H, heights = _without_negative_weights(G)
        limit = None  # a path may come back under `cutoff`
    if not _suits_dijkstra(H) or (limit is not None and limit < 0):
        for key in keys:
            yield key, lengths_and_paths(G, [key], cutoff=cutoff)
        return
    dtype = _numpy_dtype(G)
    for rows, nodes, found in _dijkstra_by_part(H, src_ids, limit, return_predecessors=True):
        sources = np.searchsorted(nodes, src_ids[rows])
        some_names = names[nodes]
        for row, i, lengths, parents in zip(rows.tolist(), sources, *found, strict=True):
            lengths, parents = _from_dijkstra(lengths, parents, i, dtype)
            if heights is not None:
                lengths += heights[nodes] - heights[nodes[i]]
            ids, paths = _paths_from(some_names, i, lengths, parents, cutoff)
            yield keys[row], (Vector.from_coo(nodes[ids], lengths[ids], size=n), paths)


def _without_negative_weights(G):
    """`(H, heights)`, where `H` has the shortest paths of `G`, as Johnson finds them.

    An edge of `H` weighs what it does in `G`, plus the height of its tail, less its head's. A
    height is the least length of a path to the node from any, so it is at most the sum of the
    first two. Raises Unbounded for a negative cycle.

    `H` is `G` if the sums could round off more than 1e-8 or so of some weight: with an edge of
    -1e12, one of 1e-3 is lost, also on the paths that do not take the first.
    """
    heights = _bellman_ford_path_length(G, list(G), name="heights").to_dense()
    tails, heads, weights = G.get_property("offdiag").to_coo()
    if heights.dtype.kind == "f":
        least = np.abs(weights[weights != 0]).min()
        if not -heights.min() * np.finfo(heights.dtype).eps < least * 2**-26:
            return G, None
    weights = weights + heights[tails] - heights[heads]
    A = Matrix.from_coo(tails, heads, weights, nrows=len(G), ncols=len(G))
    return type(G)(A, key_to_id=G._key_to_id, weight=G._weight), heights


def length_and_path(G, sources, target, *, cutoff=None, heuristic=None):
    """`(length, path)` to `target` from the nearest of `sources`. Raises NoPath if none.

    `heuristic(node, target)`, if given, estimates the length from a node to `target`, and nodes
    that seem nearer to it are searched first (A*). It saves time in a large graph. If it is ever
    more than the length, the path may not be the shortest.
    """
    G = without_nan(G)
    src_ids = np.unique(G.list_to_ids(sources))
    dst_id = G._key_to_id[target]
    # With equal weights `_search` walks breadth first and stops at the target, so it is fast as it is
    if (heuristic is not None or equal_weight(G) is None) and not G.get_property(
        "has_negative_edges+"
    ):
        found = _search_by_node(G, src_ids.tolist(), target, cutoff, heuristic)
        if found is not None:
            return found
    lengths, parents = _search(G, src_ids, cutoff, target=dst_id)
    length = lengths[dst_id].item()
    if parents[dst_id] < 0 or (cutoff is not None and length > cutoff and dst_id not in src_ids):
        raise NoPath(f"Target {target} cannot be reached from given sources")
    ids = follow(memoryview(parents).__getitem__, dst_id)
    return length, G.list_to_keys(reversed(ids))


def predecessor_and_length(G, source, *, cutoff=None):
    """`(predecessors, length)`, dicts by node in order of length from `source`, by weight.

    The predecessors of a node are all the nodes before it on a shortest path from `source`. With
    edges of weight 0 they can go round in a cycle. `cutoff` is the greatest length to give.
    """
    G = without_nan(G)
    if (weight := equal_weight(G)) is not None:
        most = _most_edges(_limit(cutoff), weight, len(G))
        preds, levels = predecessor(G, source, most)
        return preds, {node: level * weight for node, level in levels.items()}
    src_id = G._key_to_id[source]
    lengths, parents = _search(G, np.array([src_id]), cutoff)
    reached = parents >= 0
    if cutoff is not None:
        reached &= ~(lengths > cutoff)
    tails, heads, weights = G._A.to_coo()
    if weights.dtype.kind != "f":
        weights = weights.astype(np.int64)
    keep = reached[tails] & reached[heads]
    keep &= lengths[tails] + weights == lengths[heads]
    reached[src_id] = True
    ids = np.flatnonzero(reached)
    return by_nearest(G, ids, lengths[ids], tails[keep], heads[keep])


def bellman_ford_path(G, source, target):
    """A shortest path from `source` to `target`, as a list of nodes. Raises NoPath if none."""
    G = without_nan(G)
    if equal_weight(G) is not None:
        return bidirectional_shortest_path(G, source, target)
    return length_and_path(G, [source], target)[1]


def _search(G, src_ids, cutoff=None, *, target=None):
    """Each node's length from the nearest of `src_ids`, and its parent, as `find_parents` has it.

    With negative weights there are lengths over `cutoff`, as a path may come back under it. With
    `target`, only the length and the parents on the path to that id are sure to be there. Unless
    all weights are equal, a length is to the last bit the sum of weights in its own dtype.
    """
    cutoff = _limit(cutoff)
    dtype = _numpy_dtype(G)
    if (weight := equal_weight(G)) is not None:
        most = _most_edges(cutoff, weight, len(G))
        level, parent = walk(G, src_ids, target=target, max_level=most, with_parent=True)
        lengths = level.to_dense(fill_value=0).astype(dtype) * dtype.type(weight)
        return lengths, parent.to_dense(fill_value=-1)
    if _suits_dijkstra(G) and not (cutoff is not None and cutoff < 0):
        options = {"min_only": True, "return_predecessors": True}
        lengths, parents, _ = _dijkstra(_to_scipy(G), src_ids, cutoff, **options)
        return _from_dijkstra(lengths, parents, src_ids, dtype)
    if G.get_property("has_negative_edges-"):
        cutoff = None
    d = _bellman_ford_path_length(G, G.list_to_keys(src_ids), cutoff=cutoff, name="lengths")
    ids, values = d.to_coo()
    lengths = np.zeros(len(G), dtype)
    lengths[ids] = values
    reached = np.zeros(len(G), bool)
    reached[ids] = ~np.isnan(values)  # as inf after -inf is
    tails, heads, weights = G.get_property("offdiag").to_coo()
    edges = tails, heads, weights.astype(dtype)
    return lengths, find_parents(edges, lengths, reached, src_ids)


def _search_by_node(G, src_ids, target, cutoff, heuristic):
    """`length_and_path` in Python, or None if `target` is not near enough for that to be fast.

    No weight may be negative or NaN.
    """
    adj = G._adj
    starts, cols = memoryview(adj._indptr), memoryview(adj._cols)
    weights = None if adj._values is None else memoryview(adj._values)
    label = G.id_to_key.__getitem__
    dst_id = G._key_to_id[target]
    if cutoff is None:
        cutoff = np.inf
    patience = _FIRST_EDGES + (len(G) + len(cols)) // _EDGES_FOR_AN_EDGE

    lengths = dict.fromkeys(src_ids, 0)
    parents = dict(zip(src_ids, src_ids, strict=True))
    estimates = {}
    queue = [(0, 0, node, 0) for node in src_ids]  # sorted, so a heap
    while queue:
        _, _, node, length = heappop(queue)
        if node == dst_id:
            return length, G.list_to_keys(reversed(follow(parents.__getitem__, node)))
        if length > lengths[node]:
            continue
        start, stop = starts[node], starts[node + 1]
        patience -= stop - start
        if patience < 0:
            return None
        row = repeat(1) if weights is None else weights[start:stop].tolist()
        for other, weight in zip(cols[start:stop].tolist(), row, strict=False):
            total = length + weight
            if other in lengths and lengths[other] <= total:
                continue
            if heuristic is None:
                estimate = 0
            elif (estimate := estimates.get(other)) is None:
                estimate = estimates[other] = heuristic(label(other), target)
            if total + estimate > cutoff:
                continue
            lengths[other] = total
            parents[other] = node
            # Of nodes that seem as good, the one nearest to the target goes first
            heappush(queue, (total + estimate, estimate, other, total))
    raise NoPath(f"Target {target} cannot be reached from given sources")


def _limit(cutoff):
    """`cutoff`, or None for inf and NaN, which no length is greater than."""
    return cutoff if cutoff is not None and cutoff < np.inf else None


def _numpy_dtype(G):
    return dtypes.lookup_dtype(_length_dtype(G, G.get_property("offdiag"))).np_type


def _from_dijkstra(lengths, parents, src_ids, dtype):
    parents = parents.astype(np.int64)
    parents[src_ids] = src_ids
    lengths[parents < 0] = 0  # not inf, which has no integer
    return lengths.astype(dtype, copy=False), parents


def _paths_from(names, src_ids, lengths, parents, cutoff):
    """The ids reached, and the path to each by name, from what `_search` returns."""
    ids = in_tree_order(parents)
    roots = np.count_nonzero(parents[ids] == ids)
    paths = paths_in_trees(names, ids, parents[ids], roots=roots)
    if cutoff is not None:
        over = (lengths[ids] > cutoff) & ~np.isin(ids, src_ids)
        for key in names[ids[over]].tolist():
            del paths[key]
        ids = ids[~over]
    return ids, paths


def negative_edge_cycle(G):
    """Whether the graph has a cycle whose weights add up to less than 0.

    No path through such a cycle is the shortest one. A negative self-loop is one, and so is a
    negative edge of an undirected graph, which can be walked back and forth. Edges with a weight of
    NaN or inf are not used.
    """
    # TODO: use a heuristic to try to stop early
    G = without_nan_and_inf(G)
    if G.get_property("has_negative_diagonal"):
        return True
    if not G.get_property("has_negative_edges-"):
        return False
    if not G.is_directed():
        return True
    A, degrees = G.get_properties("offdiag total_degrees-")
    if G.get_property("min_element-").get() == -np.inf:
        if len(_tails_of_minus_inf(G)):
            return True
        return negative_edge_cycle(G._of(select.valuegt(A, -np.inf).new(), G._weight))
    dtype = _length_dtype(G, A)
    n = A.nrows
    # Begin from every node that has edges
    d = Vector(dtype, n, name="negative_edge_cycle")
    d(degrees.S) << 0
    cur = d.dup(name="cur")
    mask = Vector(bool, n, name="mask")
    one = unary.one[bool]
    for _i in range(n - 1):
        cur << min_plus[dtype](cur @ A)
        mask << one(cur)
        mask(binary.second) << binary.lt(cur & d)
        cur(mask.V, replace) << cur
        if cur.nvals == 0:
            return False
        d(cur.S) << cur
    cur << min_plus[dtype](cur @ A)
    mask << binary.lt(cur & d)
    if mask.reduce(monoid.lor):
        return True
    return False
