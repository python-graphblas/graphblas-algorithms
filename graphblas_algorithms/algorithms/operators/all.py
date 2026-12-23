from functools import reduce
from itertools import chain, repeat

import numpy as np
from graphblas import Matrix, binary, dtypes

from .._helpers import as_graph
from ..exceptions import GraphBlasAlgorithmException
from .binary import (
    _check_kinds,
    _merge_attrs,
    _numbered,
    _renamed,
    _shared_weight,
    _weighed,
)

__all__ = ["compose_all", "disjoint_union_all", "intersection_all", "union_all"]


def _listed(graphs, name):
    graphs = [as_graph(G) for G in graphs]
    if not graphs:
        raise ValueError(f"cannot apply {name} to an empty list")
    _check_kinds(*graphs)
    return graphs


def _merged(graphs, places, key_to_id, *, name):
    """One graph of all the edges, where `places[i]` gives the new id of each id of `graphs[i]`.

    Without `key_to_id`, the ids are the labels.
    """
    weight = _shared_weight(graphs, name)
    matrices = [_weighed(G, graphs, weight) for G in graphs]
    # A matrix with no entries has no say: it is often FP64
    seen = [A.dtype for A in matrices if A.nvals] or [matrices[0].dtype]
    if len({t.np_type.base.kind in "biufc" for t in seen}) > 1:
        # `unify` would turn the number 5 into the string "5"
        raise TypeError(
            f"{name}: no type holds both {' and '.join(sorted({t.name for t in seen}))}"
        )
    dtype = reduce(dtypes.unify, seen)
    # Of the entries for one edge the last one is kept, as NetworkX keeps the last graph's
    # value. A bare graph's edges go first: NetworkX's update with no data changes nothing.
    order = sorted(range(len(graphs)), key=lambda i: graphs[i]._weight is not None)
    rows, cols, values = [], [], []
    for i in order:
        r, c, v = matrices[i].to_coo()
        rows.append(places[i][r])
        cols.append(places[i][c])
        # The empty FP64 values of an edgeless graph would make floats of everyone's ints
        values.append(v.astype(dtype.np_type.base, copy=False))
    n = sum(map(len, places)) if key_to_id is None else len(key_to_id)
    C = Matrix.from_coo(
        np.concatenate(rows),
        np.concatenate(cols),
        np.concatenate(values),
        nrows=n,
        ncols=n,
        dtype=dtype,
        dup_op=binary.second,
        name=name,
    )
    return _merge_attrs(graphs[0]._of(C, weight, key_to_id), graphs)


def union_all(graphs, rename=()):
    """The `union` of a list of graphs, of which no two have a node in common.

    `rename` holds a prefix, or None, for the labels of each; the graphs after its end keep theirs.
    """
    graphs = _listed(graphs, "union_all")
    # `rename` may be endless, as `itertools.count()` is
    graphs = [
        _renamed(G, prefix) for G, prefix in zip(graphs, chain(rename, repeat(None)), strict=False)
    ]
    key_to_id = {}
    places = []
    for G in graphs:
        offset = len(key_to_id)
        key_to_id.update((key, offset + i) for key, i in G._key_to_id.items())
        if len(key_to_id) < offset + len(G):
            raise GraphBlasAlgorithmException(
                "The node sets of the graphs are not disjoint.\n"
                "Use `rename` to specify prefixes for the graphs or use\n"
                "disjoint_union(G1, G2, ..., GN)."
            )
        places.append(np.arange(offset, offset + len(G), dtype=np.uint64))
    return _merged(graphs, places, key_to_id, name="union_all")


def disjoint_union_all(graphs):
    """The `union` of a list of graphs with nodes numbered from 0, one graph after the other."""
    numbered = []
    places = []
    n = 0
    for G in map(as_graph, graphs):
        numbered.append(_numbered(G, n))
        places.append(np.arange(n, n + len(G), dtype=np.uint64))
        n += len(G)
    return _merged(_listed(numbered, "disjoint_union_all"), places, None, name="disjoint_union_all")


def compose_all(graphs):
    """The graph with the nodes and edges that are in any graph of a list, as `compose` joins two.

    An edge in several graphs has the weight it has in the last one that has weights.
    """
    graphs = _listed(graphs, "compose_all")
    key_to_id = {}
    for G in graphs:
        for key in G:
            key_to_id.setdefault(key, len(key_to_id))
    places = [np.fromiter(map(key_to_id.__getitem__, G), np.uint64, len(G)) for G in graphs]
    return _merged(graphs, places, key_to_id, name="compose_all")


def intersection_all(graphs):
    """The graph with the nodes and edges that are in every graph of a list, without weights."""
    first, *rest = _listed(graphs, "intersection_all")
    keys = [key for key in first if all(key in G for G in rest)]
    key_to_id = {key: i for i, key in enumerate(keys)}
    C = None
    for G in (first, *rest):
        A = G._A
        if G._key_to_id != key_to_id:
            ids = G.list_to_ids(keys)
            A = A[ids, ids].new()
        C = binary.pair[int](A & (A if C is None else C)).new(name="intersection_all")
    # Bare edges, as in NetworkX
    return first._of(C, None, key_to_id)
