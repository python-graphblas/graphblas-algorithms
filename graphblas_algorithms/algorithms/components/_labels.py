"""Component labels by FastSV, and the node sets they name."""

import numpy as np
from graphblas import Matrix, Vector, binary
from graphblas.dtypes import INT64
from graphblas.semiring import min_second

# Typed by the labels. Left to python-graphblas, the type unifies `A`'s with the labels', so a
# float `A` gives min_second[FP64], and SuiteSparse runs FP64 products against INT64 labels in
# its generic kernel. SECOND never reads `A`'s values, so any `A` takes this one.
_min_second = min_second[INT64]


def component_labels(A, *, directed=False):
    """Each node's smallest node id in its component, as an int64 array.

    FastSV (Zhang, Azad and Hu, 2020) as LAGraph runs it: hook trees together and shortcut
    until the grandparents stop changing. There is no round limit, since stopping early leaves
    a wrong partition. `A` must hold each edge in both directions unless `directed`, which reads
    it both ways (the weak components). Its values and self-loops are ignored.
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


def count_roots(labels):
    return int(np.count_nonzero(labels == np.arange(len(labels))))


def node_sets(G, labels):
    """Yield the components `labels` name as sets of node keys, by first node in `G`.

    That is NetworkX's order. `labels` must label each component by its smallest id.
    """
    if len(labels) == 0:
        return
    keys, places = G._cacheit("keys_by_id", _keys_by_id, G)
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    starts = np.flatnonzero(sorted_labels[1:] != sorted_labels[:-1]) + 1
    starts = np.concatenate(([0], starts))
    stops = np.append(starts[1:], len(labels))
    if places is not None:
        # The smallest id is not always the first node here.
        rank = np.argsort(np.minimum.reduceat(places[order], starts))
        starts, stops = starts[rank], stops[rank]
    keyed = keys[order].tolist()
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        yield set(keyed[start:stop])


def component_numbers(G, labels):
    """Each id's component number, the components numbered as `node_sets` yields them.

    An int64 array by id, and the number of components. `labels` must label each component by
    its smallest id.
    """
    n = len(labels)
    roots = np.flatnonzero(labels == np.arange(n))
    _keys, places = G._cacheit("keys_by_id", _keys_by_id, G)
    if places is not None:
        first = np.full(n, n, np.int64)
        np.minimum.at(first, labels, places)
        roots = roots[np.argsort(first[roots], kind="stable")]
    number = np.empty(n, np.int64)
    number[roots] = np.arange(len(roots))
    return number[labels], len(roots)


def _keys_by_id(G):
    """`G`'s keys indexed by id, and each id's place in `G`'s node order (None: the id itself).

    Ids follow node order in a graph converted from NetworkX, but not in every graph an operator
    builds: `union` lists the second graph's nodes first and numbers them last.
    """
    key_to_id = G._key_to_id
    n = len(key_to_id)
    keys = np.fromiter(key_to_id, object, n)
    ids = np.fromiter(key_to_id.values(), np.int64, n)
    if (ids == np.arange(n)).all():
        return keys, None
    by_id = np.empty(n, object)
    by_id[ids] = keys
    places = np.empty(n, np.int64)
    places[ids] = np.arange(n)
    return by_id, places
