from itertools import accumulate, chain, repeat

import numpy as np
from graphblas import Matrix, binary

from graphblas_algorithms.classes._values import joint_dtype

from .._helpers import as_graph
from .binary import (
    _check_kinds,
    _in_all,
    _labels_in_turn,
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
    # A matrix with no entries has no say: it is often FP64, and would make floats of ints
    seen = [A for A in matrices if A.nvals] or matrices[:1]
    if len({A.dtype.np_type.base.kind in "biufc" for A in seen}) > 1:
        # `unify` would turn the number 5 into the string "5"
        raise TypeError(
            f"{name}: no type holds both {' and '.join(sorted({A.dtype.name for A in seen}))}"
        )
    dtype = joint_dtype(*seen)
    # Of the entries for one edge the last one is kept, as NetworkX keeps the last graph's
    # value. A bare graph's edges go first: NetworkX's update with no data changes nothing.
    order = sorted(range(len(graphs)), key=lambda i: graphs[i]._weight is not None)
    rows, cols, values = [], [], []
    for i in order:
        r, c, v = matrices[i].to_coo()
        rows.append(places[i][r])
        cols.append(places[i][c])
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


def _places_in_turn(graphs):
    """The `places` of the first graph's nodes, then of the second's, and so on."""
    ends = accumulate(map(len, graphs))
    return [np.arange(n - len(G), n, dtype=np.uint64) for G, n in zip(graphs, ends, strict=True)]


def union_all(graphs, rename=()):
    """The `union` of a list of graphs, of which no two have a node in common.

    `rename` holds a prefix, or None, for the labels of each; the graphs after its end keep theirs.
    """
    graphs = _listed(graphs, "union_all")
    # `rename` may be endless, as `itertools.count()` is
    graphs = [
        _renamed(G, prefix) for G, prefix in zip(graphs, chain(rename, repeat(None)), strict=False)
    ]
    key_to_id = _labels_in_turn(graphs)
    return _merged(graphs, _places_in_turn(graphs), key_to_id, name="union_all")


def disjoint_union_all(graphs):
    """The `union` of a list of graphs with nodes numbered from 0, one graph after the other."""
    graphs = _listed(graphs, "disjoint_union_all")
    starts = accumulate(map(len, graphs[:-1]), initial=0)
    graphs = [_numbered(G, start) for G, start in zip(graphs, starts, strict=True)]
    return _merged(graphs, _places_in_turn(graphs), None, name="disjoint_union_all")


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
    return _in_all(_listed(graphs, "intersection_all"), "intersection_all")
