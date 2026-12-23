from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, nbunch_keys, networkx_errors
from ..exception import NetworkXError

__all__ = [
    "average_clustering",
    "butterflies",
    "clustering",
    "latapy_clustering",
    "robins_alexander_clustering",
]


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
    return G.vector_to_dict(result, nodes=nbunch_keys(G, nodes))


@networkx_errors()
def _latapy_clustering(G, nodes, mode):
    try:
        return algorithms.bipartite.latapy_clustering(G, nodes, mode=mode)
    except ValueError as e:
        raise NetworkXError("Mode for bipartite clustering must be: dot, min or max") from e


def latapy_clustering(G, nodes=None, mode="dot"):
    G = to_graph(G)
    nodes = None if nodes is None else list(nodes)
    return G.vector_to_dict(_latapy_clustering(G, nodes, mode), nodes=nodes)


clustering = latapy_clustering


def average_clustering(G, nodes=None, mode="dot"):
    G = to_graph(G)
    nodes = None if nodes is None else list(nodes)
    values = _latapy_clustering(G, nodes, mode).to_dense(0)
    if nodes is not None:
        values = values[G.list_to_ids(nodes)]
    return float(values.sum()) / values.size


# NetworkX's name for it when it dispatches, as `cluster.average_clustering` has the plain one
average_clustering._dispatch_name = "bipartite_average_clustering"
