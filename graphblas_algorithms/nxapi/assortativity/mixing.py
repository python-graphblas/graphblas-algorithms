from numbers import Real

import numpy as np
from graphblas import Vector

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._chunks import check_dense
from graphblas_algorithms.algorithms._helpers import to_array
from graphblas_algorithms.classes.digraph import to_graph

from .pairs import (  # noqa: F401 (NetworkX's module has the last two too)
    _attribute_by_id,
    _degree_mixing,
    _members,
    node_attribute_xy,
    node_degree_xy,
)

__all__ = [
    "attribute_mixing_dict",
    "attribute_mixing_matrix",
    "degree_mixing_dict",
    "degree_mixing_matrix",
]


def _groups(G, attribute):
    """The values of a node attribute, and a Vector with the index of each node's value."""
    index = {}
    codes = [index.setdefault(value, len(index)) for value in _attribute_by_id(G, attribute)]
    return list(index), Vector.from_dense(np.array(codes, np.int64))


def _attribute_mixing(G, attribute, nodes):
    values, groups = _groups(G, attribute)
    present, counts = algorithms.attribute_mixing(G, groups, _members(G, nodes))
    return [values[i] for i in present.tolist()], counts


def _to_dict(values, counts, normalized):
    rows, cols, counts = counts.to_coo()
    if normalized:
        counts = counts / counts.sum()
    result = {value: {} for value in values}
    for i, j, count in zip(rows.tolist(), cols.tolist(), counts.tolist(), strict=True):
        result[values[i]][values[j]] = count
    return result


def _to_array(values, counts, normalized, mapping):
    result = to_array(counts, dtype=float)
    if mapping is not None:
        known = [i for i, value in enumerate(values) if value in mapping]
        index = [mapping[values[i]] for i in known]
        by_value = result
        check_dense(len(mapping), len(mapping))
        result = np.zeros((len(mapping), len(mapping)))
        result[np.ix_(index, index)] = by_value[np.ix_(known, known)]
    return result / result.sum() if normalized else result


def _as_float(key):
    """A key of `mapping`, which may be anything, or NaN if it cannot be a degree."""
    try:
        return float(key) if isinstance(key, Real) else np.nan
    except OverflowError:  # an integer that is too large
        return np.nan


def attribute_mixing_dict(G, attribute, nodes=None, normalized=False):
    G = to_graph(G, node_attrs=[attribute])
    return _to_dict(*_attribute_mixing(G, attribute, nodes), normalized)


def attribute_mixing_matrix(G, attribute, nodes=None, mapping=None, normalized=True):
    G = to_graph(G, node_attrs=[attribute])
    return _to_array(*_attribute_mixing(G, attribute, nodes), normalized, mapping)


def degree_mixing_dict(G, x="out", y="in", weight=None, nodes=None, normalized=False):
    G = to_graph(G, weight=weight)
    return _to_dict(*_degree_mixing(G, x, y, weight, nodes), normalized)


def degree_mixing_matrix(
    G, x="out", y="in", weight=None, nodes=None, normalized=True, mapping=None
):
    G = to_graph(G, weight=weight)
    keys = None
    if mapping is not None:
        keys = np.sort(np.array([_as_float(key) for key in mapping], float))
        keys = keys[np.isfinite(keys)]
    return _to_array(*_degree_mixing(G, x, y, weight, nodes, keys), normalized, mapping)
