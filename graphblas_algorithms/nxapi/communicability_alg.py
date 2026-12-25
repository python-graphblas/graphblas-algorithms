from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_undirected_graph

from ._utils import left_to_networkx, should_run, weights_of_0

__all__ = ["communicability", "communicability_exp"]


@should_run(weights_of_0)  # NetworkX before 3.7 does not count them
@left_to_networkx(OverflowError)  # it has inf there
def communicability(G):
    G = to_undirected_graph(G)
    return G.matrix_to_dicts(algorithms.communicability(G), fill_value=0.0)


@should_run(weights_of_0)
def communicability_exp(G):
    return communicability(G)
