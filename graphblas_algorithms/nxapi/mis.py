from graphblas_algorithms import algorithms
from graphblas_algorithms.algorithms.exceptions import NotIndependent
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import draw_seed
from .exception import NetworkXUnfeasible

__all__ = ["maximal_independent_set"]


@not_implemented_for("directed")
def maximal_independent_set(G, nodes=None, seed=None):
    G = to_undirected_graph(G)
    nodes = set(nodes or ())
    if not all(node in G for node in nodes):
        raise NetworkXUnfeasible(f"{nodes} is not a subset of the nodes of G")
    try:
        rv = algorithms.maximal_independent_set(G, nodes, seed=draw_seed(seed))
    except NotIndependent as e:
        raise NetworkXUnfeasible(f"{nodes} is not an independent set of G") from e
    return G.vector_to_nodeset(rv)
