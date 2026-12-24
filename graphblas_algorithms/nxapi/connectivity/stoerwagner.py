from networkx.utils import BinaryHeap

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_undirected_graph

from ..exception import NetworkXError

__all__ = ["stoer_wagner"]


def stoer_wagner(G, weight="weight", heap=BinaryHeap):
    G = to_undirected_graph(G, weight=weight)
    if len(G) < 2:
        raise NetworkXError("graph has less than two nodes.")
    if not algorithms.is_connected(G):
        raise NetworkXError("graph is not connected.")
    if G.get_property("has_negative_edges-"):
        raise NetworkXError("graph has a negative-weighted edge.")
    value, side = algorithms.global_minimum_cut.unchecked(G, weighted=True)
    others = (~side.S).new()
    return value, tuple(G.list_to_keys(part.to_coo(values=False)[0]) for part in [side, others])
