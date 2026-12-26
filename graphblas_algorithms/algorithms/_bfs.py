"""Breadth-first search: the walks that every algorithm needing one shares."""

from itertools import accumulate, repeat

import numpy as np
from graphblas import Matrix, Vector, binary, monoid, replace, select, semiring
from graphblas.semiring import any_pair
from scipy.sparse.csgraph import breadth_first_order

from graphblas_algorithms.classes._labels import vector_from_ids
from graphblas_algorithms.classes._values import check_fits

from ._helpers import scipy_graph

# While a level has at most this many edges, a loop in Python takes less time than the calls to
# GraphBLAS for the level. So a long path costs little more than its edges, not calls per node.
_FEW_EDGES = 512
# A walk looks for such levels only when its frontier is this small.
_FEW_NODES = 64
# Changing to Python copies the matrix as CSR arrays, the first time, and what the walk has reached.
# In the time of one small level in GraphBLAS it can copy this many edges, or this many nodes
# reached; a walk changes once its small levels have cost as much as the copy will.
_EDGES_COPIED = 2**16
_NODES_COPIED = 2**12
# SciPy searches much faster than that loop, but it needs a copy of the whole graph. In the time of
# one node in the loop, it copies and searches about 100 nodes and edges. A deep walk most often
# has far to go, so it changes after about a fifth of SciPy's time: when the loop has found a node
# for each `_SCIPY_SEARCHES` nodes and edges of the graph. SciPy's calls take the time of a few
# hundred nodes besides, so the loop always gets to find the first `_SCIPY_FROM`.
_SCIPY_SEARCHES = 512
_SCIPY_FROM = 512
# The walk of a random graph or a balanced tree ends within some 25 levels. It is nearly over once
# it has found so many nodes, and SciPy would start again. So only a deeper walk goes there.
_SCIPY_DEPTH = 50
# Above this share of the nodes, each unreached node looks for a parent in the frontier ("pull"),
# instead of each frontier node visiting its neighbors ("push").
_PULL_SHARE = 0.02


def _visited(x):
    """Let `x`, the record of what a walk has reached, become a bitmap once 0.1% of it is set.

    Each level then costs the level, not a merge with everything reached so far. A bitmap takes
    memory for every entry, set or not, so `x` starts sparse, and a very large Matrix waits
    until 5% is set.
    """
    small = x.ndim == 1 or x.nrows * x.ncols <= 2**26
    x.ss.config["bitmap_switch"] = 0.001 if small else 0.05
    return x


def _adjacency(G, transpose=False):
    """The matrix a walk multiplies its frontier by: out-edges, or in-edges if `transpose`."""
    if transpose and G.is_directed():
        # Cached, so a step costs the frontier's in-edges, not a pass over all of `A`. Its
        # self-loops do no harm: a walk never steps onto a node it has visited.
        return G.get_property("AT")
    return G.get_property("offdiag")


def check_direction(direction):
    if direction not in {"out", "in", "both"}:
        raise ValueError(f'direction must be "out", "in" or "both"; got {direction!r}')


def _directions(G, direction):
    """`(push, pull)` for each kind of edge to walk; `pull` is None if it would have to be built."""
    check_direction(direction)
    A = G._A  # no value is read, so a bitmap is good, and a sparse copy takes longer than a walk
    if not G.is_directed():
        return [(A, A)]
    if direction == "out":
        return [(A, G._cache.get("AT"))]
    AT = G.get_property("AT")
    return [(AT, A)] if direction == "in" else [(A, AT), (AT, A)]


@np.errstate(over="ignore")
def lengths_of_walks(weight, most, dtype=None):
    """How long walks of 0 to `most` edges of `weight` are, as an array.

    The weight is added once for each edge, as searches add weights: 0.1 six times is 0.6, and
    6 * 0.1 is more. So a length can be compared with a cutoff, or with that of another search.
    """
    lengths = np.full(most + 1, weight, dtype)
    lengths[0] = 0
    return np.cumsum(lengths)


def walk(
    G,
    sources,
    *,
    target=None,
    max_level=None,
    direction="out",
    with_parent=False,
    resume=None,
    weight=1,
    dtype=int,
):
    """Walk breadth first from the ids `sources` and return `(level, parent)`.

    `level` holds the number of edges from the nearest source to each node reached. `parent`,
    None unless `with_parent`, holds the node before it on such a path: the first in node order
    if there are several, and the node itself for a source. `direction` is the edges to follow:
    "out", "in" or "both". The walk stops after the level that reaches the id `target`, and takes
    another only while the last is below `max_level`, as NetworkX's walks do: 1.5 allows two.
    `resume` is what an earlier call returned, to go on from its last level; it is changed. A node
    with a level below 0 there is one to go around, as if the walk had been there.

    If every edge has the same `weight`, `level` can hold the lengths of the paths, in `dtype`.
    """
    n = G._A.nrows
    if max_level is None:
        max_level = n
    directions = _directions(G, direction)
    if resume is None:
        depth = 0
        level = _visited(vector_from_ids(sources, 0, dtype, size=n, name="bfs_level"))
        parent = None
        if with_parent:
            parent = vector_from_ids(sources, sources, int, size=n, name="bfs_parent")
            _visited(parent)
    else:
        level, parent = resume
        depth = level.reduce(monoid.max).get()
        sources = select.valueeq(level, depth).new().to_coo(values=False)[0]
    lengths = accumulate(repeat(weight), initial=depth)
    next(lengths)  # that of the sources
    if with_parent:
        # "secondi" is the frontier node's own id
        step, either, q_dtype = semiring.ss.min_secondi, binary.min, int
    else:
        step, either, q_dtype = any_pair[bool], binary.any, bool
    frontier = vector_from_ids(sources, True, q_dtype, size=n, name="frontier")
    # The second kind of edge, for "both", needs a frontier of its own.
    other = Vector(q_dtype, n, name="other_frontier") if len(directions) == 2 else None
    pull_from = max(_PULL_SHARE * n, _FEW_NODES)
    csrs = None
    saved_up = 0  # small levels taken in GraphBLAS since the last change to Python
    in_python = 0  # nodes that the loop in Python has found
    while (
        depth < max_level and (size := frontier.nvals) and (target is None or target not in level)
    ):
        if size <= _FEW_NODES:
            saved_up += 1
            price = level.nvals / _NODES_COPIED
            if csrs is None:
                price += len(directions) * G._A.nvals / _EDGES_COPIED
            if saved_up > price:
                saved_up = 0
                if csrs is None:
                    csrs = [tuple(map(memoryview, push.to_csr()[:2])) for push, _pull in directions]
                was = depth
                frontier, depth, in_python = _walk_in_python(
                    csrs,
                    frontier,
                    level,
                    parent,
                    depth,
                    max_level,
                    target,
                    in_python,
                    lengths,
                    weight,
                )
                if depth > was:
                    continue
        depth += 1
        if size > pull_from:
            frontier.ss.config["bitmap_switch"] = 0.001  # to look a node up at once
        found = [
            step(frontier @ push) if pull is None or size <= pull_from else step(pull @ frontier)
            for push, pull in directions
        ]
        if other is None:
            frontier(~level.S, replace) << found[0]
        else:
            other(~level.S, replace) << found[1]
            frontier(~level.S, replace) << found[0]
            frontier << either(frontier | other)
        level(frontier.S) << next(lengths)
        if with_parent:
            parent(frontier.S) << frontier
    return level, parent


def _walk_in_python(
    csrs, frontier, level, parent, depth, max_level, target, n_found, lengths, weight
):
    """Take `walk`'s levels while they have few edges; return the frontier and depth reached.

    `n_found` is how many nodes this loop has found before in the same walk, and is returned with
    the new ones. Once they are enough for the size of the graph, and the walk is a deep one, SciPy
    does it all.
    `lengths` is an iterator, which has the length of a path to each next level.
    """
    n = level.size
    size = n + sum(len(indices) for _, indices in csrs)
    most = max(size // _SCIPY_SEARCHES, _SCIPY_FROM)
    ids, levels = level.to_coo()
    if size >= 2**31 or levels.min() < 0:
        most = n  # SciPy's indices have 32 bits, and it would go through the nodes to go around
    seen = np.zeros(n, bool)
    seen[ids] = True
    seen = memoryview(seen)
    nodes = frontier.to_coo(values=False)[0].tolist()
    ids, levels, parents = [], [], []
    while nodes and depth < max_level:
        if sum(indptr[i + 1] - indptr[i] for indptr, _ in csrs for i in nodes) > _FEW_EDGES:
            break
        if n_found > most and depth > _SCIPY_DEPTH:
            _walk_in_scipy(csrs, level, parent, max_level, target, weight)
            return Vector(frontier.dtype, n), depth, n_found
        depth += 1
        found = []
        for i in nodes:
            for indptr, indices in csrs:
                for j in indices[indptr[i] : indptr[i + 1]]:
                    if not seen[j]:
                        seen[j] = True
                        found.append(j)
                        parents.append(i)
        ids += found
        n_found += len(found)
        levels += [next(lengths)] * len(found)
        nodes = sorted(found)
        if target is not None and seen[target]:
            break
    if ids:
        new = vector_from_ids(ids, levels, level.dtype, size=n)
        level(new.S) << new
        if parent is not None:
            parent(new.S) << vector_from_ids(ids, parents, int, size=n)
    frontier = Vector.from_coo(nodes, True, dtype=frontier.dtype, size=n, name="frontier")
    return frontier, depth, n_found


def _walk_in_scipy(csrs, level, parent, max_level, target, weight):
    """Fill `level` and `parent` with all of a walk, which SciPy has to start from the sources."""
    n = level.size
    sources = select.valueeq(level, 0).new().to_coo(values=False)[0]
    csrs = [tuple(map(np.asarray, csr)) for csr in csrs]
    # SciPy walks from one node, so give it one more, with an edge to each source
    indptr, indices = csrs[0]
    graph = scipy_graph(np.append(indptr, indptr[-1] + len(sources)), np.append(indices, sources))
    ids, depths = scipy_levels(graph, n, directed=len(csrs) == 1)
    hops = np.full(n + 1, -2)  # -2: not reached
    hops[ids] = depths - 1
    hops = hops[:n]
    if target is not None and hops[target] >= 0:
        max_level = min(max_level, hops[target])
    ids = np.flatnonzero((hops >= 0) & (hops < max_level + 1))
    lengths = lengths_of_walks(weight, hops.max())[hops[ids]]
    level << Vector.from_coo(ids, lengths, dtype=level.dtype, size=n)
    if parent is not None:
        # SciPy's own predecessors are not the first in node order
        first = np.full(n, n)
        for indptr, indices in csrs:
            tails = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr).astype(np.int64))
            follows = np.flatnonzero(hops[tails] + 1 == hops[indices])
            last_to_first = follows[::-1]  # so the first in node order is written last, and stays
            found = np.full(n, n)
            found[indices[last_to_first]] = tails[last_to_first]
            first = np.minimum(first, found)
        first[sources] = sources
        parent << Vector.from_coo(ids, first[ids], size=n)


def scipy_levels(graph, source, *, directed=True):
    """`(ids, levels)` of the nodes that SciPy finds from `source`, the nearest first.

    `graph` is as `scipy_graph` makes it. If not `directed`, edges are followed both ways.
    """
    ids, parents = breadth_first_order(graph, source, directed=directed)
    # SciPy finds the children of a node one after the other, so those of a level are the next
    # level, and it ends where the children of its last node do.
    n_children = np.bincount(parents[ids[1:]], minlength=len(parents))
    last_child = memoryview(np.cumsum(n_children[ids]))
    ends, end, last = [0], 0, len(ids) - 1
    while end < last:
        end = last_child[end]
        ends.append(end)
    return ids, np.repeat(np.arange(len(ends)), np.diff(ends, prepend=-1))


def by_level(level, values=None):
    """Sort what `walk` returned by level: `(starts, ids, values)`.

    The nodes of level `i` are `ids[starts[i] : starts[i + 1]]`, in node order. `values` is a
    Vector with an entry for each node reached, such as `parent`.
    """
    ids, levels = level.to_coo()
    values = True if values is None else values.to_coo(indices=False)[1]
    n_levels = int(levels.max(initial=-1)) + 1
    # GraphBLAS sorts by row faster than NumPy sorts
    return Matrix.from_coo(levels, ids, values, nrows=n_levels, ncols=level.size).to_csr()


@np.errstate(over="ignore")
def walk_each(G, sources, *, max_level=None, with_parent=False, weight=1, dtype=int):
    """`walk` from each of `sources`, ids or None for every node, at once: a row for each."""
    A = G.get_property("A")
    n = A.nrows
    if sources is None:
        sources = np.arange(n, dtype=np.uint64)
    if max_level is None:
        max_level = n
    k = len(sources)
    if k == 0:
        # Made of a scalar, as below, its columns would have sums in SuiteSparse:GraphBLAS 10.5
        return Matrix(dtype, 0, n, name="bfs_levels"), Matrix(int, 0, n) if with_parent else None
    rows = np.arange(k, dtype=np.uint64)
    shape = {"nrows": k, "ncols": n}
    level = _visited(Matrix.from_coo(rows, sources, 0, dtype=dtype, **shape, name="bfs_levels"))
    parent = None
    if with_parent:
        parent = _visited(Matrix.from_coo(rows, sources, sources, dtype=int, **shape))
        step, q_dtype = semiring.ss.min_secondi, int
    else:
        step, q_dtype = any_pair[bool], bool
    frontier = Matrix.from_coo(rows, sources, True, dtype=q_dtype, **shape, name="frontier")
    depth, length = 0, level.dtype.np_type.type(0)
    while depth < max_level:
        depth += 1
        frontier(~level.S, replace) << step(frontier @ A)
        if frontier.nvals == 0:
            break
        check_fits(np.array([depth]), level.dtype.np_type)
        length += weight
        level(frontier.S) << length
        if with_parent:
            parent(frontier.S) << frontier
    return level, parent
