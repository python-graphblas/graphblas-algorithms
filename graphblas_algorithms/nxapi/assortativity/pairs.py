import numpy as np

from graphblas_algorithms.algorithms.assortativity import _mix_degrees
from graphblas_algorithms.classes.digraph import to_graph

__all__ = ["node_attribute_xy", "node_degree_xy"]


def _check_xy(G, x, y):
    if G.is_directed():
        for kind in [x, y]:
            if kind not in {"in", "out"}:
                raise KeyError(kind)


def _members(G, nodes):
    """The nodes of `G` in `nodes`, or None if that is None."""
    return None if nodes is None else [node for node in set(nodes) if node in G]


def _attribute_by_id(G, attribute):
    """The value of a node attribute at each id: None, as in NetworkX, for a node without it."""
    column = G._node_attrs.get(attribute, {})
    return [column.get(node) for node in G]


def _degree_mixing(G, x, y, weight, nodes, keys=None):
    _check_xy(G, x, y)
    degrees, counts = _mix_degrees(
        G, x, y, weighted=weight is not None, nodes=_members(G, nodes), keys=keys
    )
    return degrees.tolist(), counts


def node_degree_xy(G, x="out", y="in", weight=None, nodes=None):
    G = to_graph(G, weight=weight)
    degrees, counts = _degree_mixing(G, x, y, weight, nodes)
    for i, j, count in zip(*(array.tolist() for array in counts.to_coo()), strict=True):
        for _ in range(count):
            yield degrees[i], degrees[j]


def node_attribute_xy(G, attribute, nodes=None):
    G = to_graph(G, node_attrs=[attribute])
    values = _attribute_by_id(G, attribute)
    rows, cols, _ = G._A.to_coo(values=False)
    if nodes is not None:
        chosen = np.isin(rows, G.list_to_ids(_members(G, nodes)))
        rows, cols = rows[chosen], cols[chosen]
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
        yield values[i], values[j]
