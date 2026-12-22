import numpy as np

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .pairs import _check_xy, _members, node_degree_xy  # noqa: F401 (NetworkX's module has it too)

__all__ = ["degree_mixing_dict", "degree_mixing_matrix"]


def degree_mixing_dict(G, x="out", y="in", weight=None, nodes=None, normalized=False):
    G = to_graph(G, weight=weight)
    _check_xy(G, x, y)
    degrees, counts = algorithms.degree_mixing(
        G, x, y, weighted=weight is not None, nodes=_members(G, nodes)
    )
    degrees = degrees.tolist()
    rows, cols, counts = counts.to_coo()
    if normalized:
        counts = counts / counts.sum()
    result = {degree: {} for degree in degrees}
    for i, j, count in zip(rows.tolist(), cols.tolist(), counts.tolist(), strict=True):
        result[degrees[i]][degrees[j]] = count
    return result


def degree_mixing_matrix(
    G, x="out", y="in", weight=None, nodes=None, normalized=True, mapping=None
):
    G = to_graph(G, weight=weight)
    _check_xy(G, x, y)
    degrees, counts = algorithms.degree_mixing(
        G, x, y, weighted=weight is not None, nodes=_members(G, nodes)
    )
    result = counts.to_dense(fill_value=0, dtype=float)
    if mapping is not None:
        degrees = degrees.tolist()
        known = [i for i, degree in enumerate(degrees) if degree in mapping]
        index = [mapping[degrees[i]] for i in known]
        by_degree = result
        result = np.zeros((len(mapping), len(mapping)))
        result[np.ix_(index, index)] = by_degree[np.ix_(known, known)]
    return result / result.sum() if normalized else result
