from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import NotBipartite
from graphblas_algorithms.classes.digraph import to_graph
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from .._utils import can_run, nbunch_keys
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
    if nodes is None:
        return G.vector_to_nodemap(result)
    keys = nbunch_keys(G, nodes)
    return dict(zip(keys, result.to_dense()[G.list_to_ids(keys)].tolist(), strict=True))


def _latapy_clustering(G, nodes, mode):
    """The coefficients, and the row numbers of `nodes`, which is a list or None."""
    try:
        result = algorithms.bipartite.latapy_clustering(G, nodes, mode=mode)
    except NotBipartite as e:
        raise NetworkXError(*e.args) from e
    except ValueError as e:
        raise NetworkXError("Mode for bipartite clustering must be: dot, min or max") from e
    return result, G.list_to_ids(nodes)


def latapy_clustering(G, nodes=None, mode="dot"):
    G = to_graph(G)
    nodes = None if nodes is None else list(nodes)
    result, ids = _latapy_clustering(G, nodes, mode)
    if nodes is None:
        return G.vector_to_nodemap(result)
    return dict(zip(nodes, result.to_dense(0)[ids].tolist(), strict=True))


clustering = latapy_clustering


def average_clustering(G, nodes=None, mode="dot"):
    G = to_graph(G)
    nodes = None if nodes is None else list(nodes)
    result, ids = _latapy_clustering(G, nodes, mode)
    values = result.to_dense(0)
    if nodes is not None:
        values = values[ids]
    return float(values.sum()) / values.size


# NetworkX's name for it when it dispatches, as `cluster.average_clustering` has the plain one
average_clustering._dispatch_name = "bipartite_average_clustering"
