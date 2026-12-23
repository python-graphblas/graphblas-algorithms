from graphblas_algorithms.classes._values import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

from ._utils import should_run

__all__ = ["to_dict_of_lists", "to_edgelist"]


def _at_hand(bound):
    return "NetworkX reads the edges where they are"


@should_run(_at_hand)
def to_dict_of_lists(G, nodelist=None):
    G = to_graph(G)
    if nodelist is None:
        return {node: list(neighbors) for node, neighbors in G.adjacency()}
    nodes = set(nodelist)
    return {node: [nbr for nbr in G.neighbors(node) if nbr in nodes] for node in nodelist}


@should_run(_at_hand)
def to_edgelist(G, nodelist=None):
    G = to_graph(G, weight=PRESERVE)
    return G.edges(nodelist, data=True)
