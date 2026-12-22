from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, nbunch_keys

__all__ = ["butterflies", "robins_alexander_clustering"]


def _undirected_only(bound):
    if bound["G"].is_directed():
        return "directed graphs are not supported"
    return None


@can_run(_undirected_only)
def robins_alexander_clustering(G):
    G = to_undirected_graph(G)
    return algorithms.bipartite.robins_alexander_clustering(G)


@not_implemented_for("directed")
def butterflies(G, nodes=None):
    G = to_undirected_graph(G)
    result = algorithms.bipartite.butterflies(G)
    if nodes is None:
        return G.vector_to_nodemap(result)
    keys = nbunch_keys(G, nodes)
    return dict(zip(keys, result.to_dense()[G.list_to_ids(keys)].tolist(), strict=True))
