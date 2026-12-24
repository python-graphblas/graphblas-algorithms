"""Component labels by FastSV, and the node sets they name."""

from itertools import pairwise

import numpy as np
from graphblas import Vector, binary
from graphblas.dtypes import INT64
from graphblas.semiring import min_second
from scipy.sparse.csgraph import breadth_first_order, connected_components

from .._helpers import as_sparse, scipy_graph

# SECOND never reads `A`'s values. Typed INT64, since a float `A` would otherwise give
# min_second[FP64], which SuiteSparse runs on INT64 labels in its slow generic kernel.
_min_second = min_second[INT64]


def weak_component_labels(A, *, directed=False):
    """Each node's smallest node id in its component, as an int64 array.

    FastSV (Zhang, Azad and Hu, 2020) as LAGraph runs it: hook trees together and shortcut
    until the grandparents stop changing. `A` must be symmetric unless `directed`, which reads
    each edge both ways and so gives the weak components. Values and self-loops are ignored.

    SciPy's `connected_components` is two to seven times faster on a path or a grid in which
    neighbors have row numbers close together. With the same nodes in random order, and on most
    other large graphs, it is two to seven times slower.
    """
    A = as_sparse(A)
    n = A.nrows
    parent = Vector.from_dense(np.arange(n, dtype=np.int64))
    # Each node starts at the smallest id among itself and its neighbors.
    parent(binary.min) << _min_second(A @ parent)
    if directed:
        parent(binary.min) << _min_second(A.T @ parent)
    mngp = parent.dup()
    gp = parent
    parent = grandparent = parent.to_dense()
    while True:
        # mngp(i): the smallest grandparent among i's neighbors, kept from round to round.
        mngp(binary.min) << _min_second(A @ gp)
        if directed:
            mngp(binary.min) << _min_second(A.T @ gp)
        smallest = mngp.to_dense()
        hooked = np.minimum(smallest, grandparent)
        # Hook each tree's root: a parent takes the smallest mngp among its children.
        np.minimum.at(hooked, parent, smallest)
        parent, before = hooked, grandparent
        grandparent = parent[parent]
        if np.array_equal(grandparent, before):
            return parent
        gp = Vector.from_dense(grandparent)


def weak_labels(G):
    """`weak_component_labels` of the graph `G`, which keeps them."""
    return G._cacheit(
        "weak_component_labels", lambda: weak_component_labels(G._A, directed=G.is_directed())
    )


def largest_piece(G):
    """The most nodes in a weak component of `G`, and so the most that a walk can reach."""
    return int(np.bincount(weak_labels(G), minlength=1).max())


def by_pieces(G, ids, size):
    """Yield `(H, keep, part, sources)` for `size` of `ids` at a time, those of a piece together.

    `H` is the part of `G` in the weak components that hold `ids[part]`, `G` itself if that is all.
    No walk from them leaves it, so a search that costs every node it is given, reached or not, is
    not given the rest. `keep` has the ids in `G` of the nodes of `H`, increasing, and `sources`
    the ids in `H` of `ids[part]`.
    """
    labels = weak_labels(G)
    order = np.argsort(labels[ids], kind="stable")
    for start in range(0, len(ids), size):
        part = order[start : start + size]
        held = np.zeros(len(labels), bool)
        held[labels[ids[part]]] = True
        keep = np.flatnonzero(held[labels])
        H = G
        if len(keep) < len(labels):
            H = G._of(G._A[keep, keep].new(), G._weight)
        yield H, keep, part, np.searchsorted(keep, ids[part]).astype(np.uint64)


def strong_component_labels(A):
    """Each node's smallest node id in its strongly connected component, as an int64 array.

    SciPy's walk is linear in the nodes and edges whatever their shape. Values are ignored.
    """
    indptr, indices, _ = A.to_csr()
    count, number = connected_components(scipy_graph(indptr, indices), connection="strong")
    return smallest_ids(count, number)[number]


def smallest_ids(count, number):
    """The smallest id with each of the numbers below `count`; `number` holds one for each id."""
    ids = np.arange(len(number))
    smallest = np.empty(count, np.int64)
    smallest[number[::-1]] = ids[::-1]  # the last assignment to a place is the one that stays
    return smallest


def spanning_walk(indptr, indices):
    """Walk a whole undirected graph breadth first: its nodes in order, and the one before each.

    It starts from an extra node, numbered after the others, that is joined to the first node of
    each component.
    """
    count, number = connected_components(scipy_graph(indptr, indices), directed=False)
    # GraphBLAS gives uint64, which NumPy would make float64 with a Python int or an int64 array.
    joined = scipy_graph(
        np.append(indptr.astype(np.int64), len(indices) + count),
        np.append(indices.astype(np.int64), smallest_ids(count, number)),
    )
    return breadth_first_order(joined, len(indptr) - 1)


def component_numbers(labels):
    """Number the components from 0 by smallest node id: each node's number, and how many."""
    roots = labels == np.arange(len(labels))
    return (np.cumsum(roots) - 1)[labels], int(np.count_nonzero(roots))


def count_roots(labels):
    return int(np.count_nonzero(labels == np.arange(len(labels))))


def node_sets(G, labels):
    """Yield the components `labels` name as sets of labels, by smallest row number."""
    if len(labels) == 0:
        return
    order = np.argsort(labels, kind="stable")
    keys = G.keys_by_id()[order].tolist()
    changes = np.flatnonzero(np.diff(labels[order])) + 1
    for start, stop in pairwise([0, *changes.tolist(), len(labels)]):
        yield set(keys[start:stop])
