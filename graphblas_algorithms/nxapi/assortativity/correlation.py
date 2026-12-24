import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._labels import vector_from_ids
from graphblas_algorithms.classes.digraph import to_graph

from .mixing import (  # noqa: F401 (NetworkX's module has the last two too)
    _groups,
    attribute_mixing_matrix,
    degree_mixing_matrix,
)
from .pairs import _check_xy, _members, node_degree_xy  # noqa: F401 (as above)

__all__ = [
    "attribute_assortativity_coefficient",
    "degree_assortativity_coefficient",
    "degree_pearson_correlation_coefficient",
    "numeric_assortativity_coefficient",
]


def attribute_assortativity_coefficient(G, attribute, nodes=None):
    G = to_graph(G, node_attrs=[attribute])
    _, groups = _groups(G, attribute)
    return algorithms.attribute_assortativity_coefficient(G, groups, _members(G, nodes))


def numeric_assortativity_coefficient(G, attribute, nodes=None):
    G = to_graph(G, node_attrs=[attribute])
    column = G._node_attrs.get(attribute, {})
    nodes = list(G if nodes is None else nodes)
    chosen = {column[node] for node in nodes}
    # NetworkX leaves out an edge to a value that none of `nodes` has
    counted = [node for node, value in column.items() if value in chosen]
    values = np.array([column[node] for node in counted])
    if values.dtype.kind not in "biuf":
        raise TypeError(f"The values of {attribute!r} must be bools, floats or 64-bit integers")
    values = vector_from_ids(G.list_to_ids(counted), values, size=len(G))
    return algorithms.numeric_assortativity_coefficient(G, values, nodes)


def degree_assortativity_coefficient(G, x="out", y="in", weight=None, nodes=None):
    G = to_graph(G, weight=weight)
    _check_xy(G, x, y)
    return algorithms.degree_assortativity_coefficient(
        G, x, y, weighted=weight is not None, nodes=_members(G, nodes)
    )


# NetworkX computes the same number in two ways
def degree_pearson_correlation_coefficient(G, x="out", y="in", weight=None, nodes=None):
    return degree_assortativity_coefficient(G, x, y, weight, nodes)
