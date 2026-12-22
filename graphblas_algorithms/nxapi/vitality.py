from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from .wiener import _answer

__all__ = ["closeness_vitality"]


def closeness_vitality(G, node=None, weight=None, wiener_index=None):
    G = to_graph(G, weight=weight)
    if node is not None and node not in G:
        # Nothing is removed.
        whole = _answer(algorithms.wiener_index, G)
        return (whole if wiener_index is None else wiener_index) - whole
    if len(G) == 0 and wiener_index is not None:
        return {}
    nodes = None if node is None else [node]
    result = _answer(
        lambda G: algorithms.closeness_vitality(G, nodes, wiener_index=wiener_index), G
    )
    return G.vector_to_nodemap(result) if node is None else result[G._key_to_id[node]].value
