from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

__all__ = ["node_degree_xy"]


def _check_xy(G, x, y):
    if G.is_directed():
        for kind in [x, y]:
            if kind not in {"in", "out"}:
                raise KeyError(kind)


def _members(G, nodes):
    """The nodes of `G` in `nodes`, or None if that is None."""
    return None if nodes is None else [node for node in set(nodes) if node in G]


def node_degree_xy(G, x="out", y="in", weight=None, nodes=None):
    G = to_graph(G, weight=weight)
    _check_xy(G, x, y)
    degrees, counts = algorithms.degree_mixing(
        G, x, y, weighted=weight is not None, nodes=_members(G, nodes)
    )
    degrees = degrees.tolist()
    for i, j, count in zip(*(array.tolist() for array in counts.to_coo()), strict=True):
        for _ in range(count):
            yield degrees[i], degrees[j]
