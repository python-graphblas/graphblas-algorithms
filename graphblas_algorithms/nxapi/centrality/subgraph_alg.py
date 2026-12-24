from networkx.utils import not_implemented_for

from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_undirected_graph

from .._utils import left_to_networkx, should_run, weights_of_0

__all__ = [
    "communicability_betweenness_centrality",
    "estrada_index",
    "subgraph_centrality",
    "subgraph_centrality_exp",
]


@should_run(weights_of_0)
@left_to_networkx(OverflowError)  # it has inf there
def subgraph_centrality(G, *, normalized=False):
    G = to_undirected_graph(G)
    return G.vector_to_dict(algorithms.subgraph_centrality(G, normalized=normalized))


@should_run(weights_of_0)
def subgraph_centrality_exp(G, *, normalized=False):
    return subgraph_centrality(G, normalized=normalized)


# Where nodes are too far apart, NetworkX has rough numbers. OverflowError stays, as it has only NaN
# there, after an exponential for each of some 700 nodes or more.
@should_run(weights_of_0)
@left_to_networkx(ValueError)
def communicability_betweenness_centrality(G):
    G = to_undirected_graph(G)
    return G.vector_to_dict(algorithms.communicability_betweenness_centrality(G))


# NetworkX refuses in `subgraph_centrality`, which its function calls
@should_run(weights_of_0)
@not_implemented_for("directed")
def estrada_index(G):
    return algorithms.estrada_index(to_undirected_graph(G))
