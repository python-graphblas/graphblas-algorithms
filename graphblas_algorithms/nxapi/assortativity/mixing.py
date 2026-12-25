import math
from numbers import Real

import numpy as np
from graphblas import Matrix, Vector, binary, dtypes

from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms._chunks import check_dense
from graphblas_algorithms.algorithms._helpers import to_array
from graphblas_algorithms.algorithms.assortativity import ROUNDING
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


def _by_key(G, degrees, counts, mapping):
    """The groups of `_degree_mixing`, each by the key of `mapping` that it is but for rounding.

    The keys may be degrees from NetworkX, which adds the weights in an order of its own.
    """
    x = np.array(degrees)
    if x.dtype.kind != "f":
        return degrees, counts
    keys = sorted(k for k in mapping if isinstance(k, Real) and math.isfinite(k))
    if not keys:
        return degrees, counts
    ordered = np.array(keys, float)
    nearest = np.searchsorted(ordered[1:] / 2 + ordered[:-1] / 2, x)
    size = np.abs(x)
    if G.get_property("has_negative_edges+"):
        # Where weights cancel, the rounding is that of larger numbers
        size[:] = size.max(where=np.isfinite(size), initial=0)
    # Each of up to `len(G)` additions may round. For a node with 100,000 edges it can be 2e-12
    rounding = max(ROUNDING, len(G) * np.finfo(float).eps)
    if G._A.dtype == dtypes.FP32:  # added in float32 for the keys, but in float64 for `degrees`
        rounding = 1e-5
    is_near = np.abs(ordered[nearest] - x) < rounding * size
    index = {}
    new = np.empty(x.size, np.int64)  # the number of each group, the same for two with one key
    for i, degree in enumerate(degrees):
        key = keys[nearest[i]] if is_near[i] and degree not in mapping else degree
        new[i] = index.setdefault(key, len(index))
    rows, cols, values = counts.to_coo()
    n = len(index)
    counts = Matrix.from_coo(new[rows], new[cols], values, nrows=n, ncols=n, dup_op=binary.plus)
    return list(index), counts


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
    degrees, counts = _degree_mixing(G, x, y, weight, nodes)
    if mapping is not None:
        degrees, counts = _by_key(G, degrees, counts, mapping)
    return _to_array(degrees, counts, normalized, mapping)
