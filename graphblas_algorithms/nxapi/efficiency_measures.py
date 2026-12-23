from graphblas_algorithms import algorithms
from graphblas_algorithms.classes.graph import to_undirected_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import one_search, should_run
from .exception import NodeNotFound

__all__ = ["efficiency", "global_efficiency", "local_efficiency"]


@should_run(one_search)
@not_implemented_for("directed")
def efficiency(G, u, v):
    G = to_undirected_graph(G)
    if u not in G or v not in G:
        raise NodeNotFound(f"Either source {u} or target {v} is not in G")
    return algorithms.efficiency(G, u, v)


@not_implemented_for("directed")
def global_efficiency(G):
    G = to_undirected_graph(G)
    return algorithms.global_efficiency(G, weighted=False)


@not_implemented_for("directed")
def local_efficiency(G):
    G = to_undirected_graph(G)
    return algorithms.local_efficiency(G)
