"""Component labels by FastSV, and the node sets they name."""

from itertools import pairwise

import numpy as np
from graphblas import Matrix, Vector, binary
from graphblas.dtypes import INT64
from graphblas.semiring import min_second
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

# SECOND never reads `A`'s values. Typed INT64, since a float `A` would otherwise give
# min_second[FP64], which SuiteSparse runs on INT64 labels in its slow generic kernel.
_min_second = min_second[INT64]


def component_labels(A, *, directed=False):
    """Each node's smallest node id in its component, as an int64 array.

    FastSV (Zhang, Azad and Hu, 2020) as LAGraph runs it: hook trees together and shortcut
    until the grandparents stop changing. `A` must be symmetric unless `directed`, which reads
    each edge both ways and so gives the weak components. Values and self-loops are ignored.
    """
    n = A.nrows
    parent = Vector.from_dense(np.arange(n, dtype=np.int64))
    # Each node starts at the smallest id among itself and its neighbors.
    parent(binary.min) << _min_second(A @ parent)
    if directed:
        parent(binary.min) << _min_second(A.T @ parent)
    px = parent.to_dense()
    gp = parent.dup()
    mngp = parent.dup()
    colptr = np.arange(n + 1, dtype=np.uint64)
    while True:
        # mngp(i): the smallest grandparent among i's neighbors, kept from round to round.
        mngp(binary.min) << _min_second(A @ gp)
        if directed:
            mngp(binary.min) << _min_second(A.T @ gp)
        # Hook each tree's root: a parent takes the smallest mngp among its children, gathered
        # by C, which holds one entry per column j, at row px[j].
        C = Matrix.from_csc(colptr, px, True, nrows=n)
        parent(binary.min) << _min_second(C @ mngp)
        parent(binary.min) << binary.min(mngp | gp)
        px = parent.to_dense()
        gp_next = Vector.from_dense(px[px])
        if gp_next.isequal(gp):
            return px
        gp = gp_next


def strong_component_labels(A):
    """Each node's smallest node id in its strongly connected component, as an int64 array.

    SciPy's walk is linear in the nodes and edges whatever their shape. Values are ignored.
    """
    indptr, indices, _ = A.to_csr()
    count, number = connected_components(scipy_graph(indptr, indices), connection="strong")
    return smallest_ids(count, number)[number]


def scipy_graph(indptr, indices):
    """The graph of these CSR arrays, for `scipy.sparse.csgraph` functions that read no weight."""
    n = len(indptr) - 1
    # SciPy takes no other type of index.
    return csr_array(
        (np.ones(len(indices)), indices.astype(np.int32), indptr.astype(np.int32)), (n, n)
    )


def smallest_ids(count, number):
    """The smallest id with each of the numbers below `count`; `number` holds one for each id."""
    ids = np.arange(len(number))
    smallest = np.empty(count, np.int64)
    smallest[number[::-1]] = ids[::-1]  # the last assignment to a place is the one that stays
    return smallest


def component_numbers(labels):
    """Number the components from 0 by smallest node id: each node's number, and how many."""
    roots = labels == np.arange(len(labels))
    return (np.cumsum(roots) - 1)[labels], int(np.count_nonzero(roots))


def count_roots(labels):
    return int(np.count_nonzero(labels == np.arange(len(labels))))


def node_sets(G, labels):
    """Yield the components `labels` name as sets of node keys, by smallest node id."""
    if len(labels) == 0:
        return
    order = np.argsort(labels, kind="stable")
    keys = G._cacheit("keys_by_id", _keys_by_id, G)[order].tolist()
    changes = np.flatnonzero(np.diff(labels[order])) + 1
    for start, stop in pairwise([0, *changes.tolist(), len(labels)]):
        yield set(keys[start:stop])


def _keys_by_id(G):
    key_to_id = G._key_to_id
    n = len(key_to_id)
    keys = np.empty(n, object)
    keys[np.fromiter(key_to_id.values(), np.int64, n)] = np.fromiter(key_to_id, object, n)
    return keys
