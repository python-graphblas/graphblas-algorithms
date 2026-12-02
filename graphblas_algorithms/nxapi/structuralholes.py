import functools
import math

import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.components._labels import _keys_by_id
from graphblas_algorithms.classes.digraph import to_graph

from .exception import NetworkXError

__all__ = ["constraint", "effective_size"]


def mutual_weight(G, u, v, weight=None):
    G = to_graph(G, weight=weight)
    return algorithms.mutual_weight(G, u, v)


def _has_scipy():
    # NetworkX takes its sparse path for `nodes=None` only when SciPy imports.
    try:
        import scipy  # noqa: F401
    except ImportError:
        return False
    return True


def _check_weights(G, weight, name):
    """Refuse weights NetworkX's arithmetic and this one's could disagree on.

    Served: positive finite numbers, integers added in floats. A weight of zero or less
    divides by zero or drops a neighbor in one of NetworkX's two paths and not the other, and
    a bool adds as `or` in its sparse path.
    """
    if weight is None or G._weight is None:
        return
    kind = G._A.dtype.np_type.kind
    if kind not in "iuf":
        raise NotImplementedError(f"{name} with {G._A.dtype} weights is left to networkx")
    values = G._A.to_coo(rows=False, columns=False)[2]
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise NotImplementedError(
            f"{name} with weights that are not all positive and finite is left to networkx"
        )


def _by_node(G, values):
    """NetworkX's `dict(zip(G, values))`, from `values` by id."""
    keys, places = G._cacheit("keys_by_id", _keys_by_id, G)
    if places is not None:
        order = np.argsort(places)
        keys, values = keys[order], values[order]
    return dict(zip(keys.tolist(), values.tolist(), strict=True))


def _requested(G, nodes):
    """The keys of `nodes` and their ids, looked up as NetworkX's `G[v]` looks each up.

    So the first key `G` lacks raises KeyError, and an unhashable one TypeError.
    """
    key_to_id = G._key_to_id
    keys = list(nodes)
    return keys, np.array([key_to_id[key] for key in keys], np.int64)


def _per_node(kernel, G, nodes):
    """NetworkX's loop: `{v: kernel(v) for v in nodes}`, with each node computed once."""
    keys, ids = _requested(G, G if nodes is None else nodes)
    if not keys:
        return {}
    unique, inverse = np.unique(ids, return_inverse=True)
    values = kernel(G, unique)[inverse]
    return dict(zip(keys, values.tolist(), strict=True))


def constraint(G, nodes=None, weight=None):
    G = to_graph(G, weight=weight)
    _check_weights(G, weight, "constraint")
    if nodes is None and _has_scipy():
        if len(G) == 0:
            raise NetworkXError("Graph has no nodes or edges")
        return _by_node(G, algorithms.constraint(G))
    return _per_node(algorithms.constraint, G, nodes)


@functools.cache
def _effective_size_scales_by_row():
    """Whether this NetworkX's sparse `effective_size` scales each row by its largest weight.

    Before networkx/networkx#8906 it scaled each column by that column's largest instead,
    which gives other answers on a weighted or directed graph. Ask the NetworkX installed,
    on a graph where the two differ: True, False, or None if it gives neither.
    """
    import networkx as nx

    import graphblas_algorithms as ga

    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 3.0), (0, 2, 2.0), (2, 3, 5.0)])
    answer = nx.effective_size(G, weight="weight", backend="networkx")[1]
    probe = ga.Graph.from_networkx(G, weight="weight")
    for by_row_max in [True, False]:  # 1.15 and 1.45: apart by far more than rounding
        if math.isclose(algorithms.effective_size(probe, by_row_max=by_row_max)[1], answer):
            return by_row_max
    return None


def effective_size(G, nodes=None, weight=None):
    G = to_graph(G, weight=weight)
    _check_weights(G, weight, "effective_size")
    if nodes is None and _has_scipy():
        if len(G) == 0:
            raise NetworkXError("Graph has no nodes or edges")
        by_row_max = True  # every weight is 2 in an undirected graph read without weights
        if G.is_directed() or G._weight is not None:
            by_row_max = _effective_size_scales_by_row()
            if by_row_max is None:
                raise NotImplementedError(
                    "effective_size: this networkx scales its weights in a way not known here"
                )
        return _by_node(G, algorithms.effective_size(G, by_row_max=by_row_max))
    if not G.is_directed() and weight is None:
        return _per_node(algorithms.effective_size_unweighted, G, nodes)
    return _per_node(algorithms.effective_size, G, nodes)
