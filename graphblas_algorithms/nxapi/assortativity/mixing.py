import numpy as np
from graphblas import Vector

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .pairs import (  # noqa: F401 (NetworkX's module has the last two too)
    _check_xy,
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
    """The values of a node attribute, and a Vector with the index of each node's value.

    A node without the attribute has the value None, as in NetworkX.
    """
    column = G._node_attrs.get(attribute, {})
    index = {}
    codes = [index.setdefault(column.get(node), len(index)) for node in G]
    return list(index), Vector.from_dense(np.array(codes, np.int64))


def _attribute_mixing(G, attribute, nodes):
    values, groups = _groups(G, attribute)
    present, counts = algorithms.attribute_mixing(G, groups, _members(G, nodes))
    return [values[i] for i in present.tolist()], counts


def _degree_mixing(G, x, y, weight, nodes):
    _check_xy(G, x, y)
    degrees, counts = algorithms.degree_mixing(
        G, x, y, weighted=weight is not None, nodes=_members(G, nodes)
    )
    return degrees.tolist(), counts


def _to_dict(values, counts, normalized):
    rows, cols, counts = counts.to_coo()
    if normalized:
        counts = counts / counts.sum()
    result = {value: {} for value in values}
    for i, j, count in zip(rows.tolist(), cols.tolist(), counts.tolist(), strict=True):
        result[values[i]][values[j]] = count
    return result


def _to_array(values, counts, normalized, mapping):
    result = counts.to_dense(fill_value=0, dtype=float)
    if mapping is not None:
        known = [i for i, value in enumerate(values) if value in mapping]
        index = [mapping[values[i]] for i in known]
        by_value = result
        result = np.zeros((len(mapping), len(mapping)))
        result[np.ix_(index, index)] = by_value[np.ix_(known, known)]
    return result / result.sum() if normalized else result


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
    return _to_array(*_degree_mixing(G, x, y, weight, nodes), normalized, mapping)
