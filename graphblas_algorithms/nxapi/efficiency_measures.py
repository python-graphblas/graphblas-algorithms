from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_undirected_graph

from ._utils import check_ends, one_search, should_run

__all__ = ["efficiency", "global_efficiency", "local_efficiency"]


@should_run(one_search)
def efficiency(G, u, v):
    G = to_undirected_graph(G)
    check_ends(G, u, v)
    return algorithms.efficiency(G, u, v)


def global_efficiency(G):
    G = to_undirected_graph(G)
    return algorithms.global_efficiency(G, weighted=False)


def local_efficiency(G):
    G = to_undirected_graph(G)
    return algorithms.local_efficiency(G)
