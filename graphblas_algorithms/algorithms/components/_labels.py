"""Component labels, and the node sets they name."""

from itertools import pairwise

import graphblas as gb
import numpy as np
from graphblas import Matrix, Vector, binary
from graphblas.dtypes import UINT64
from graphblas.semiring import any_second, min_second
from scipy.sparse.csgraph import breadth_first_order, connected_components

from .._helpers import as_sparse, scipy_graph

# SECOND never reads `A`'s values, but python-graphblas would choose a type for both. In UINT64
# nothing is less than 0, so MIN leaves a row at the first 0 that it meets.
_any_second = any_second[UINT64]
_min_second = min_second[UINT64]
_FEW_ENTRIES = 2**14
_BLOCK = 2**15  # nodes whose roots are found at once, few enough to stay in cache


def weak_component_labels(A, *, directed=False):
    """Each node's smallest node id in its component, as an int64 array.

    `A` must be symmetric unless `directed`, which reads each edge both ways and so gives the weak
    components. Values and self-loops are ignored.

    SciPy's walk is quicker on small graphs, and on large ones it is mostly several times slower.
    """
    n = A.nrows
    if n > 2**16 and A.nvals < n // 2:
        # Many nodes have no edge, so look only at the others.
        rows, cols, _ = A.to_coo(values=False)
        joined = np.zeros(n, bool)
        joined[rows] = joined[cols] = True
        ids = np.flatnonzero(joined)
        labels = np.arange(n)
        labels[ids] = np.arange(len(ids))  # at first their numbers in the smaller matrix
        # Quicker than A[ids, ids]
        A = Matrix.from_coo(labels[rows], labels[cols], True, nrows=len(ids), ncols=len(ids))
        labels[ids] = ids[weak_component_labels(A, directed=directed)]
        return labels
    if A.nvals < _FEW_ENTRIES:
        return _walk(A, "weak")
    if directed:
        A = as_sparse(A)  # for the products by A.T, which are slow if `A` is a bitmap
    if gb.backend == "suitesparse" and A.ss.orientation == "columnwise":
        A = A.T  # has the same components, and its rows are at hand
    # In each round a tree of nodes joins the least tree next to it, if that is less than itself,
    # and trees that then hang together become one. At first each node is a tree, and any neighbor
    # will do, which takes one entry of a row.
    labels = _least_around(_any_second, A, np.arange(n), directed)
    # This makes `labels` the roots, which is what they should be if no tree joins another later.
    number, count = _numbered(labels)
    while count > 1:
        number = _largest_first(number, count)
        least = _least_around(_min_second, A, number, directed)
        ids = np.flatnonzero(least < number)
        if len(ids) == 0:
            return smallest_ids(count, number)[number] if labels is None else labels
        labels = None
        parent = np.arange(count)
        np.minimum.at(parent, number[ids], least[ids])
        # Numbered anew, so that the next round is as small as what is left
        step, count = _numbered(parent)
        number = step[number]
    return np.zeros(n, np.int64)


def _least_around(semiring, A, number, directed):
    """The least of each node's number and those that `semiring` finds among its neighbors."""
    v = Vector.from_dense(number.view(np.uint64))
    least = v.dup()  # with `v` for both SuiteSparse:GraphBLAS could not add the product in place
    least(binary.min) << semiring(A @ v)
    if directed:
        least(binary.min) << semiring(A.T @ v)
    return least.to_dense().view(np.int64)


def _numbered(parent):
    """Number the trees from 0 in the order of their roots: each node's number, and how many.

    No parent may be greater than its child. `parent` is overwritten.
    """
    # Block by block, so what lies above a block is a root already
    for start in range(0, len(parent), _BLOCK):
        block = parent[start : start + _BLOCK]
        while not np.array_equal(above := parent[block], block):
            block[:] = above
    return component_numbers(parent)


def _largest_first(number, count):
    """The numbers, with 0 for the largest tree unless that is small. Its rows meet a 0 at once."""
    some = np.bincount(number[:: len(number) // 1000 or 1])
    largest = some.argmax()
    if largest and some[largest] > some.sum() // 32:
        order = np.arange(count)
        order[[0, largest]] = largest, 0
        number = order[number]
    return number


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

    Values are ignored.
    """
    return _walk(A, "strong")


def _walk(A, connection):
    """Component labels by SciPy's walk, linear in the nodes and edges whatever their shape."""
    indptr, indices, _ = A.to_csr()
    count, number = connected_components(scipy_graph(indptr, indices), connection=connection)
    return smallest_ids(count, number)[number]


def smallest_ids(count, number):
    """The smallest id with each of the numbers below `count`; `number` holds one for each id."""
    ids = np.arange(len(number))
    smallest = np.empty(count, np.int64)
    smallest[number[::-1]] = ids[::-1]  # the last assignment to a place is the one that stays
    return smallest


def spanning_walk(indptr, indices, *, directed=True):
    """Walk a whole undirected graph breadth first: its nodes in order, and the one before each.

    It starts from an extra node, numbered after the others, that is joined to the first node of
    each component. Give `directed=False` if the edges are there one way only.
    """
    count, number = connected_components(scipy_graph(indptr, indices), directed=False)
    # GraphBLAS gives uint64, which NumPy would make float64 with a Python int or an int64 array.
    joined = scipy_graph(
        np.append(indptr.astype(np.int64), len(indices) + count),
        np.append(indices.astype(np.int64), smallest_ids(count, number)),
    )
    return breadth_first_order(joined, len(indptr) - 1, directed=directed)


def component_numbers(labels):
    """Number the components from 0 by smallest node id: each node's number, and how many."""
    roots = np.flatnonzero(labels == np.arange(len(labels)))
    number = np.empty(len(labels), np.int64)
    number[roots] = np.arange(len(roots))
    return number[labels], len(roots)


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
