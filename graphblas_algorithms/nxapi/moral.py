from graphblas_algorithms import algorithms
from graphblas_algorithms.classes._utils import PRESERVE
from graphblas_algorithms.classes.digraph import to_directed_graph
from graphblas_algorithms.utils import not_implemented_for

from ._utils import adds_bare_edges, should_run

__all__ = ["moral_graph"]


@should_run(adds_bare_edges)
@not_implemented_for("undirected")
def moral_graph(G):
    G = to_directed_graph(G, weight=PRESERVE)
    return algorithms.moral_graph(G)
