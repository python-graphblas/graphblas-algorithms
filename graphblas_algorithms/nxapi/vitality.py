from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import networkx_errors

__all__ = ["closeness_vitality"]


@networkx_errors(dijkstra=True)
def closeness_vitality(G, node=None, weight=None, wiener_index=None):
    G = to_graph(G, weight=weight)
    if node is not None and node not in G:
        # Nothing is removed.
        whole = algorithms.wiener_index(G, weighted=True)
        return (whole if wiener_index is None else wiener_index) - whole
    if len(G) == 0 and wiener_index is not None:
        return {}
    nodes = None if node is None else [node]
    result = algorithms.closeness_vitality(G, nodes, weighted=True, wiener_index=wiener_index)
    return G.vector_to_dict(result) if node is None else result[G._key_to_id[node]].value
