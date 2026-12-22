from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_graph

from .._utils import can_run, no_data_to_lose
from ..exception import NetworkXError

__all__ = [
    "complement",
    "reverse",
]


def complement(G):
    G = to_graph(G)
    return algorithms.complement(G)


def _reverse_loses_no_data(bound):
    import networkx as nx

    # NetworkX before 3.7 does not say that `reverse` keeps the data.
    return None if nx.reverse.preserve_edge_attrs else no_data_to_lose(bound)


@can_run(_reverse_loses_no_data)
def reverse(G, copy=True):
    G = to_graph(G, weight=PRESERVE)
    try:
        return algorithms.reverse(G, copy=copy)
    except algorithms.exceptions.GraphBlasAlgorithmException as e:
        raise NetworkXError(*e.args) from e
