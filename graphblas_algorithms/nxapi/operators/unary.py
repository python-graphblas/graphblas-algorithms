from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run
from ..exception import NetworkXError

__all__ = [
    "complement",
    "reverse",
]


def complement(G):
    G = to_graph(G)
    return algorithms.complement(G)


def _no_data_to_lose(bound):
    """NetworkX before 3.7 converts for `reverse` without the data its result keeps."""
    import networkx as nx

    G = bound["G"]
    if nx.reverse.preserve_edge_attrs or not isinstance(G, nx.Graph):
        return None
    if any(data for *_edge, data in G.edges(data=True)) or any(
        data for _node, data in G.nodes(data=True)
    ):
        return "this NetworkX does not hand over the edge weights and node data that reverse keeps"
    return None


@can_run(_no_data_to_lose)
def reverse(G, copy=True):
    G = to_graph(G, weight=PRESERVE)
    try:
        return algorithms.reverse(G, copy=copy)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e
